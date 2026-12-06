! SPDX-License-Identifier: GPL-3.0-or-later
! Generate IEEE-754 hex reference vectors against compiled MESA 26.4.1 (`libstar.a`)
! for `star` hydro equations (#1247):
!   - eps_grav.f90
!   - hydro_eqns.f90
!   - hydro_energy.f90
!   - hydro_momentum.f90
!   - hydro_riemann.f90
!   - hydro_temperature.f90
!   - hydro_chem_eqns.f90
!   - hydro_alpha_rti_eqns.f90
!   - tdc_hydro.f90
!   - mix_info.f90 (RTI mixing)
!   - star_utils.f90 (calc_Ptot_ad_tw, set_energy_eqn_scal) & solver_support::set_xscale_info
program gen_hydro_eqns_oracles
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use math_lib, only: MATH_BACKEND, math_exp => exp, math_log => log
   use const_def, only: dp, pi, pi4, ln10, four_thirds_pi, msun, rsun, lsun, secyer, &
      standard_cgrav, crad, clight, convective_mixing, no_mixing
   use chem_def, only: ih1, ihe4, ic12, in14, io16
   use star_def, only: star_info, star_ptr
   use star_lib, only: alloc_star, free_star, starlib_init, star_setup, &
      star_set_kap_and_eos_handles, star_set_colors_handles, star_set_net
   use star_job_ctrls_io, only: set_default_star_job_controls, store_star_job_controls
   use ctrls_io, only: set_default_controls, store_controls
   use alloc, only: allocate_star_info_arrays, alloc_star_info_old_arrays, &
      update_nvar_allocs, set_var_info
   use hydro_vars, only: set_hydro_vars
   use hydro_eqns, only: eval_equ
   use hydro_energy, only: do1_energy_eqn
   use hydro_momentum, only: do1_momentum_eqn, do1_radius_eqn, do_surf_momentum_eqn
   use hydro_riemann, only: do1_Riemann_momentum_eqn, do_surf_Riemann_dudt_eqn, do_uface_and_Pface
   use hydro_temperature, only: do1_dlnT_dm_eqn, do1_gradT_eqn, do1_alt_dlnT_dm_eqn
   use hydro_chem_eqns, only: do1_chem_eqns
   use hydro_alpha_rti_eqns, only: do1_dalpha_RTI_dt_eqn
   use eps_grav, only: eval_eps_grav_and_partials, zero_eps_grav_and_partials
   use tdc_hydro, only: set_viscosity_vars_TDC, compute_tdc_Eq_div_w_face, &
      compute_tdc_Uq_face, compute_tdc_Uq_dm_cell
   use mix_info, only: set_dPdr_dRhodr_info, set_RTI_mixing_info, set_dxdt_mix
   use star_utils, only: calc_Ptot_ad_tw, set_energy_eqn_scal
   use solver_support, only: set_xscale_info
   use auto_diff_support, only: auto_diff_real_star_order1, assignment(=)
   implicit none

   integer, parameter :: NZ_MAX = 5, NSP = 8, NVAR_MAX = 20
   character(len=512) :: mesa_dir, out_path, sdk_ver, mesa_ver, fflags_str
   integer :: ierr, u, id, rc
   type(star_info), pointer :: s
   logical :: arrays_ready = .false.
   real(dp), allocatable, target :: eq_lblk(:), eq_dblk(:), eq_ublk(:)

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_hydro_eqns_oracles.tsv'
   end if

   ierr = 0
   call alloc_star(id, ierr)
   if (ierr /= 0) stop 'alloc_star failed'
   call star_ptr(id, s, ierr)
   if (ierr /= 0) stop 'star_ptr failed'
   call set_default_star_job_controls()
   call store_star_job_controls(s, ierr)
   if (ierr /= 0) stop 'store_star_job_controls failed'
   s%job%mesa_dir = trim(mesa_dir)
   s%inlist_fname = ''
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
   write(u, '(A)') '# SPYRES MESA 26.4.1 hydro equations/Riemann/eps_grav/RTI oracle vectors (#1247)'
   write(u, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend: ' // trim(adjustl(MATH_BACKEND))
   write(u, '(A)') '# compiler: ' // trim(f90_compiler_version())
   write(u, '(A)') '# fflags: ' // trim(adjustl(fflags_str))
   write(u, '(A)') 'case_id' // char(9) // 'role' // char(9) // 'field' // char(9) // &
      'part' // char(9) // 'raw_bits_hex' // char(9) // 'decimal'

   rc = 0
   call emit_rti_and_alpha_cases()
   call emit_chem_and_xscale_cases()
   call emit_temperature_cases()
   call emit_momentum_and_riemann_cases()
   call emit_energy_and_tdc_cases()
   call emit_eps_grav_cases()
   call emit_hydro_eqns_cases()
   close(u)
   write(*, '(A,I0,A)') 'Wrote ', rc, ' hydro oracle rows.'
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

   real(dp) function hexd(bits)
      integer(int64), intent(in) :: bits
      hexd = transfer(bits, 0d0)
   end function hexd

   real(dp) function nan_q()
      nan_q = hexd(int(Z'7FF8000000000000', int64))
   end function nan_q

   real(dp) function neg_zero()
      neg_zero = hexd(int(Z'8000000000000000', int64))
   end function neg_zero

   real(dp) function pos_inf()
      pos_inf = hexd(int(Z'7FF0000000000000', int64))
   end function pos_inf

   real(dp) function neg_inf()
      neg_inf = hexd(int(Z'FFF0000000000000', int64))
   end function neg_inf

   subroutine emit_real(cid, role, fld, val)
      character(len=*), intent(in) :: cid, role, fld
      real(dp), intent(in) :: val
      character(len=20) :: hbuf
      character(len=32) :: dbuf
      write(hbuf, '(A,Z16.16)') '0x', transfer(val, 0_int64)
      write(dbuf, '(ES25.17E3)') val
      write(u, '(A)') trim(cid) // char(9) // trim(role) // char(9) // trim(fld) // &
         char(9) // 'val' // char(9) // trim(hbuf) // char(9) // trim(adjustl(dbuf))
      rc = rc + 1
   end subroutine emit_real

   subroutine emit_int(cid, role, fld, iv)
      character(len=*), intent(in) :: cid, role, fld
      integer, intent(in) :: iv
      character(len=32) :: ibuf
      write(ibuf, '(I0)') iv
      write(u, '(A)') trim(cid) // char(9) // trim(role) // char(9) // trim(fld) // &
         char(9) // 'int' // char(9) // '-' // char(9) // trim(adjustl(ibuf))
      rc = rc + 1
   end subroutine emit_int

   subroutine emit_bool(cid, role, fld, b)
      character(len=*), intent(in) :: cid, role, fld
      logical, intent(in) :: b
      call emit_int(cid, role, fld, merge(1, 0, b))
   end subroutine emit_bool

   character(len=40) function idx1(prefix, i0)
      character(len=*), intent(in) :: prefix
      integer, intent(in) :: i0
      write(idx1, '(A,I0)') trim(prefix), i0
   end function idx1

   character(len=48) function idx2(prefix, i0, j0)
      character(len=*), intent(in) :: prefix
      integer, intent(in) :: i0, j0
      write(idx2, '(A,I0,A,I0)') trim(prefix), i0, '_', j0
   end function idx2

   character(len=56) function idx3(prefix, k0, i0, j0)
      character(len=*), intent(in) :: prefix
      integer, intent(in) :: k0, i0, j0
      write(idx3, '(A,I0,A,I0,A,I0)') trim(prefix), k0, '_', i0, '_', j0
   end function idx3

   subroutine reset_base_star(nz, u_flag, v_flag, rti_flag, w_div_wc_flag, do_chem)
      integer, intent(in) :: nz
      logical, intent(in) :: u_flag, v_flag, rti_flag, w_div_wc_flag, do_chem
      integer :: k, j, nv
      integer, save :: prev_nvh = 0, prev_nvc = 0
      real(dp) :: vol00, dm_k, r_k, lnr_k, m_tot, lnd0(NZ_MAX), lnt0(NZ_MAX)

      call set_default_controls()
      call store_controls(s, ierr)
      if (ierr /= 0) stop 'store_controls failed'

      s%nz = nz
      s%species = NSP
      s%u_flag = u_flag
      s%v_flag = v_flag
      s%RTI_flag = rti_flag
      s%w_div_wc_flag = w_div_wc_flag
      s%rsp_flag = .false.
      s%rsp2_flag = .false.
      s%rotation_flag = .false.
      s%use_mass_corrections = .false.
      s%use_other_momentum = .false.
      s%use_other_momentum_implicit = .false.
      s%use_other_energy = .false.
      s%use_other_energy_implicit = .false.
      s%use_other_eps_grav = .false.
      s%use_other_pressure = .false.
      s%use_other_cgrav = .false.
      s%use_other_surface_PT = .false.
      s%report_ierr = .false.
      s%stop_for_bad_nums = .false.
      s%doing_check_partials = .false.
      s%doing_relax = .false.
      s%do_burn = do_chem
      s%do_mix = .false.
      s%op_split_burn = .false.
      s%model_number = 2
      s%solver_iter = 1
      s%solver_call_number = 1
      s%dt = 1.0d8
      s%dt_next = 1.0d8
      s%dt_old = 1.0d8
      s%why_Tlim = 0
      s%retry_message = ''
      s%MLT_option = 'Cox'
      s%mixing_length_alpha = 2.0d0
      s%kap_rq%Zbase = 0.02d0
      s%atm_option = 'T_tau'
      s%atm_T_tau_relation = 'Eddington'
      s%atm_T_tau_opacity = 'fixed'
      ! Reset step-work & equation switches not part of set_default_controls()
      s%using_velocity_time_centering = .false.
      s%include_P_in_velocity_time_centering = .false.
      s%include_L_in_velocity_time_centering = .false.
      s%use_P_d_1_div_rho_form_of_work_when_time_centering_velocity = .false.
      s%P_theta_for_velocity_time_centering = 0.5d0
      s%L_theta_for_velocity_time_centering = 0.5d0
      s%use_dPrad_dm_form_of_T_gradient_eqn = .false.
      s%use_flux_limiting_with_dPrad_dm_form = .false.
      s%use_gradT_actual_vs_gradT_MLT_for_T_gradient_eqn = .false.
      s%use_RSP_L_eqn_outer_BC = .false.
      s%mlt_Pturb_factor = 0d0
      s%use_Pvsc_art_visc = .false.
      s%dedt_RTI_diffusion_factor = 0d0
      s%energy_eqn_option = 'dedt'
      s%eps_grav_form_for_energy_eqn = .false.
      s%eps_grav_factor = 1d0
      s%include_composition_in_eps_grav = .false.
      s%use_time_centered_eps_grav = .false.
      s%TDC_alpha_M = 0d0
      s%TDC_include_eturb_in_energy_equation = .false.
      s%velocity_logT_lower_bound = -1d99
      s%drag_coefficient = 0d0
      s%RTI_C_X_factor = 0d0
      s%alpha_RTI_diffusion_factor = 0d0
      s%min_chem_eqn_scale = 0d0
      s%xa_scale = 1d-4
      s%use_fixed_Psurf_outer_BC = .false.
      s%fixed_Psurf = 0d0
      s%d_vc_dv = 1d0

      call set_var_info(s, ierr)
      if (ierr /= 0) stop 'set_var_info failed'
      nv = s%nvar_hydro + merge(NSP, 0, do_chem)
      s%nvar_chem = merge(NSP, 0, do_chem)
      s%nvar_total = nv

      if (.not. arrays_ready) then
         s%nz_old = NZ_MAX
         s%prev_mesh_nz = NZ_MAX
         s%zero_when_allocate = .true.
         call allocate_star_info_arrays(s, ierr)
         if (ierr /= 0) stop 'allocate_star_info_arrays failed'
         call alloc_star_info_old_arrays(s, ierr)
         if (ierr /= 0) stop 'alloc_star_info_old_arrays failed'
         if (allocated(s%equ1)) deallocate(s%equ1)
         allocate(s%equ1(NVAR_MAX * NZ_MAX), &
            eq_lblk(NVAR_MAX * NVAR_MAX * NZ_MAX), &
            eq_dblk(NVAR_MAX * NVAR_MAX * NZ_MAX), &
            eq_ublk(NVAR_MAX * NVAR_MAX * NZ_MAX))
         arrays_ready = .true.
         prev_nvh = s%nvar_hydro
         prev_nvc = s%nvar_chem
      else if (s%nvar_hydro /= prev_nvh .or. s%nvar_chem /= prev_nvc) then
         call update_nvar_allocs(s, prev_nvh, merge(-1, prev_nvc, prev_nvc == 0), ierr)
         if (ierr /= 0) error stop 'update_nvar_allocs failed'
         prev_nvh = s%nvar_hydro
         prev_nvc = s%nvar_chem
      end if

      s%equ(1:nv, 1:nz) => s%equ1(1:nv * nz)
      s%lblk(1:nv, 1:nv, 1:nz) => eq_lblk(1:nv * nv * nz)
      s%dblk(1:nv, 1:nv, 1:nz) => eq_dblk(1:nv * nv * nz)
      s%ublk(1:nv, 1:nv, 1:nz) => eq_ublk(1:nv * nv * nz)
      s%equ1 = 0d0
      eq_lblk = 0d0
      eq_dblk = 0d0
      eq_ublk = 0d0
      s%x_scale = 1d0
      s%solver_dx = 0d0

      m_tot = 1.0d0 * msun
      s%mstar = m_tot
      s%xmstar = m_tot
      s%mstar_old = m_tot
      s%xmstar_old = m_tot
      s%M_center = 0d0
      s%R_center = 0d0
      s%L_center = 0d0
      s%v_center = 0d0
      s%star_mass = 1.0d0

      ! Realistic solar-like densities/temperatures from photosphere (k=1) inward (k=5)
      lnd0 = [-14.0d0, -8.5d0, -3.5d0, 1.0d0, 4.2d0]
      lnt0 = [9.0d0, 11.2d0, 13.5d0, 15.2d0, 16.4d0]

      s%xa = 0d0
      do k = 1, nz
         s%xa(1, k) = 0.70d0
         s%xa(3, k) = 0.28d0
         s%xa(4, k) = 0.005d0
         s%xa(6, k) = 0.010d0
         s%xa(7, k) = 0.005d0
         s%xa_start(:, k) = s%xa(:, k)
         s%xa_old(:, k) = s%xa(:, k)
         s%xa_sub_xa_start(:, k) = 0d0
      end do

      vol00 = four_thirds_pi * s%R_center**3
      do k = nz, 1, -1
         dm_k = m_tot / real(nz, dp)
         s%dq(k) = 1.0d0 / real(nz, dp)
         s%dm(k) = dm_k
         s%dq_old(k) = s%dq(k)
         s%q(k) = real(nz - k + 1, dp) / real(nz, dp)
         s%q_old(k) = s%q(k)
         s%m(k) = m_tot * s%q(k)
         s%m_grav(k) = s%m(k)
         s%m_grav_start(k) = s%m(k)
         s%cgrav(k) = standard_cgrav
         s%mass_correction(k) = 1d0
         s%fp_rot(k) = 1d0
         s%ft_rot(k) = 1d0
         s%lnd(k) = lnd0(k)
         s%rho(k) = math_exp(lnd0(k))
         s%lnT(k) = lnt0(k)
         s%T(k) = math_exp(lnt0(k))
         s%L(k) = lsun * (0.2d0 + 0.8d0 * real(nz - k + 1, dp) / real(nz, dp))
         vol00 = vol00 + dm_k / s%rho(k)
         lnr_k = math_log(vol00 / four_thirds_pi) / 3d0
         s%lnR(k) = lnr_k
         s%r(k) = math_exp(lnr_k)
         r_k = s%r(k)
         s%grav(k) = s%cgrav(k) * s%m_grav(k) / (r_k * r_k)
         s%rmid(k) = 0.5d0 * r_k
         if (k < nz) s%rmid(k) = 0.5d0 * (r_k + s%r(k+1))
      end do
      do k = 1, nz
         if (k == 1) then
            s%dm_bar(k) = 0.5d0 * s%dm(1)
         else
            s%dm_bar(k) = 0.5d0 * (s%dm(k - 1) + s%dm(k))
         end if
      end do

      s%xh = 0d0
      s%xh(s%i_lnd, 1:nz) = s%lnd(1:nz)
      s%xh(s%i_lnT, 1:nz) = s%lnT(1:nz)
      s%xh(s%i_lnR, 1:nz) = s%lnR(1:nz)
      s%xh(s%i_lum, 1:nz) = s%L(1:nz)
      s%xh_start(1:s%nvar_hydro, 1:nz) = s%xh(1:s%nvar_hydro, 1:nz)
      s%xh_old(1:s%nvar_hydro, 1:nz) = s%xh(1:s%nvar_hydro, 1:nz)

      s%lnd_start(1:nz) = s%lnd(1:nz)
      s%lnT_start(1:nz) = s%lnT(1:nz)
      s%lnR_start(1:nz) = s%lnR(1:nz)
      s%L_start(1:nz) = s%L(1:nz)
      s%rho_start(1:nz) = s%rho(1:nz)
      s%T_start(1:nz) = s%T(1:nz)
      s%r_start(1:nz) = s%r(1:nz)
      s%rmid_start(1:nz) = s%rmid(1:nz)
      s%v(1:nz) = 0d0; s%v_start(1:nz) = 0d0; s%dxh_v(1:nz) = 0d0
      s%u(1:nz) = 0d0; s%u_start(1:nz) = 0d0; s%dxh_u(1:nz) = 0d0
      s%dxh_lnd(1:nz) = 0d0; s%dxh_lnT(1:nz) = 0d0; s%dxh_lnR(1:nz) = 0d0
      s%dxh_alpha_RTI(1:nz) = 0d0
      s%alpha_RTI(1:nz) = 0d0; s%alpha_RTI_start(1:nz) = 0d0
      s%sig(1:nz) = 0d0; s%sig_RTI(1:nz) = 0d0; s%sigmid_RTI(1:nz) = 0d0
      s%eta_RTI(1:nz) = 0d0; s%etamid_RTI(1:nz) = 0d0; s%boost_for_eta_RTI(1:nz) = 0d0
      s%dPdr_dRhodr_info(1:nz) = -1d0
      s%Pvsc_start(1:nz) = -1d99
      s%mlt_vc_old(1:nz) = 0d0
      s%okay_to_set_mlt_vc = .true.
      s%have_mlt_vc = .false.
      s%tau(1:nz) = [2d0 / 3d0, 10d0, 1d4, 1d8, 1d11]
      s%mixing_type(1:nz) = no_mixing
      do k = 1, nz
         s%extra_heat(k) = 0d0
      end do
      s%irradiation_heat(1:nz) = 0d0; s%eps_mdot(1:nz) = 0d0
      s%d_dxdt_mix_dxm1 = 0d0; s%d_dxdt_mix_dx00 = 0d0; s%d_dxdt_mix_dxp1 = 0d0
      s%dxdt_mix = 0d0

      call set_hydro_vars( &
         s, 1, nz, .true., .false., .true., .false., .false., .false., .false., &
         .true., .true., .true., .true., .true., .true., .false., ierr)
      if (ierr /= 0) stop 'set_hydro_vars in reset_base_star failed'

      s%lnPeos_start(1:nz) = s%lnPeos(1:nz)
      s%Peos_start(1:nz) = s%Peos(1:nz)
      s%lnPgas_start(1:nz) = s%lnPgas(1:nz)
      s%energy_start(1:nz) = s%energy(1:nz)
      s%lnS_start(1:nz) = s%lnS(1:nz)
      s%csound_start(1:nz) = s%csound(1:nz)
      s%omega_start(1:nz) = s%omega(1:nz)
      s%ye_start(1:nz) = s%ye(1:nz)
      s%j_rot_start(1:nz) = s%j_rot(1:nz)
      s%eps_nuc_start(1:nz) = s%eps_nuc(1:nz)
      s%non_nuc_neu_start(1:nz) = s%non_nuc_neu(1:nz)
      s%grada_start(1:nz) = s%grada(1:nz)
      s%chiT_start(1:nz) = s%chiT(1:nz)
      s%chiRho_start(1:nz) = s%chiRho(1:nz)
      s%cp_start(1:nz) = s%cp(1:nz)
      s%Cv_start(1:nz) = s%Cv(1:nz)
      s%dE_dRho_start(1:nz) = s%dE_dRho(1:nz)
      s%gam_start(1:nz) = s%gam(1:nz)
      s%zbar_start(1:nz) = s%zbar(1:nz)
      s%mu_start(1:nz) = s%mu(1:nz)
      s%phase_start(1:nz) = s%phase(1:nz)
      s%latent_ddlnT_start(1:nz) = s%latent_ddlnT(1:nz)
      s%latent_ddlnRho_start(1:nz) = s%latent_ddlnRho(1:nz)
      s%opacity_start(1:nz) = s%opacity(1:nz)
      s%dxdt_nuc_start(1:NSP, 1:nz) = s%dxdt_nuc(1:NSP, 1:nz)
      s%total_internal_energy_old = sum(s%energy_start(1:nz) * s%dm(1:nz))
   end subroutine reset_base_star

   subroutine emit_star_snapshot(cid, with_chem)
      use eos_def, only: i_lnE, i_lnS, i_chiRho, i_chiT, i_Cp, i_Cv, &
         i_grad_ad, i_gamma1, i_latent_ddlnT, i_latent_ddlnRho
      character(len=*), intent(in) :: cid
      logical, intent(in) :: with_chem
      integer :: k, j, jj, nz_cur
      nz_cur = s%nz
      call emit_int(cid, 'in', 'nz', nz_cur)
      call emit_int(cid, 'in', 'nvar', s%nvar_total)
      call emit_real(cid, 'in', 'dt', s%dt)
      call emit_real(cid, 'in', 'mstar', s%mstar)
      call emit_real(cid, 'in', 'xmstar', s%xmstar)
      call emit_real(cid, 'in', 'r_center', s%R_center)
      call emit_real(cid, 'in', 'm_center', s%M_center)
      call emit_real(cid, 'in', 'l_center', s%L_center)
      call emit_real(cid, 'in', 'v_center', s%v_center)
      call emit_real(cid, 'in', 'tot_int_e_old', s%total_internal_energy_old)
      do k = 1, nz_cur
         call emit_real(cid, 'in', idx1('dm_', k - 1), s%dm(k))
         call emit_real(cid, 'in', idx1('dq_', k - 1), s%dq(k))
         call emit_real(cid, 'in', idx1('dm_bar_', k - 1), s%dm_bar(k))
         call emit_real(cid, 'in', idx1('m_', k - 1), s%m(k))
         call emit_real(cid, 'in', idx1('q_', k - 1), s%q(k))
         call emit_real(cid, 'in', idx1('m_grav_', k - 1), s%m_grav(k))
         call emit_real(cid, 'in', idx1('cgrav_', k - 1), s%cgrav(k))
         call emit_real(cid, 'in', idx1('lnd_', k - 1), s%lnd(k))
         call emit_real(cid, 'in', idx1('rho_', k - 1), s%rho(k))
         call emit_real(cid, 'in', idx1('lnT_', k - 1), s%lnT(k))
         call emit_real(cid, 'in', idx1('T_', k - 1), s%T(k))
         call emit_real(cid, 'in', idx1('lnR_', k - 1), s%lnR(k))
         call emit_real(cid, 'in', idx1('r_', k - 1), s%r(k))
         call emit_real(cid, 'in', idx1('L_', k - 1), s%L(k))
         call emit_real(cid, 'in', idx1('v_', k - 1), s%v(k))
         call emit_real(cid, 'in', idx1('u_', k - 1), s%u(k))
         call emit_real(cid, 'in', idx1('lnd_start_', k - 1), s%lnd_start(k))
         call emit_real(cid, 'in', idx1('rho_start_', k - 1), s%rho_start(k))
         call emit_real(cid, 'in', idx1('lnT_start_', k - 1), s%lnT_start(k))
         call emit_real(cid, 'in', idx1('T_start_', k - 1), s%T_start(k))
         call emit_real(cid, 'in', idx1('lnR_start_', k - 1), s%lnR_start(k))
         call emit_real(cid, 'in', idx1('r_start_', k - 1), s%r_start(k))
         call emit_real(cid, 'in', idx1('L_start_', k - 1), s%L_start(k))
         call emit_real(cid, 'in', idx1('v_start_', k - 1), s%v_start(k))
         call emit_real(cid, 'in', idx1('u_start_', k - 1), s%u_start(k))
         call emit_real(cid, 'in', idx1('lnT_old_', k - 1), s%xh_old(s%i_lnT, k))
         call emit_real(cid, 'in', idx1('dxh_lnd_', k - 1), s%dxh_lnd(k))
         call emit_real(cid, 'in', idx1('dxh_lnT_', k - 1), s%dxh_lnT(k))
         call emit_real(cid, 'in', idx1('dxh_lnR_', k - 1), s%dxh_lnR(k))
         call emit_real(cid, 'in', idx1('dxh_v_', k - 1), s%dxh_v(k))
         call emit_real(cid, 'in', idx1('dxh_u_', k - 1), s%dxh_u(k))
         call emit_real(cid, 'in', idx1('Peos_', k - 1), s%Peos(k))
         call emit_real(cid, 'in', idx1('lnPeos_', k - 1), s%lnPeos(k))
         call emit_real(cid, 'in', idx1('Peos_start_', k - 1), s%Peos_start(k))
         call emit_real(cid, 'in', idx1('energy_', k - 1), s%energy(k))
         call emit_real(cid, 'in', idx1('energy_start_', k - 1), s%energy_start(k))
         call emit_real(cid, 'in', idx1('entropy_', k - 1), s%entropy(k))
         call emit_real(cid, 'in', idx1('lnS_start_', k - 1), s%lnS_start(k))
         call emit_real(cid, 'in', idx1('csound_', k - 1), s%csound(k))
         call emit_real(cid, 'in', idx1('csound_start_', k - 1), s%csound_start(k))
         call emit_real(cid, 'in', idx1('cp_', k - 1), s%cp(k))
         call emit_real(cid, 'in', idx1('cp_start_', k - 1), s%cp_start(k))
         call emit_real(cid, 'in', idx1('cv_', k - 1), s%Cv(k))
         call emit_real(cid, 'in', idx1('chiRho_', k - 1), s%chiRho(k))
         call emit_real(cid, 'in', idx1('chiRho_start_', k - 1), s%chiRho_start(k))
         call emit_real(cid, 'in', idx1('chiT_', k - 1), s%chiT(k))
         call emit_real(cid, 'in', idx1('chiT_start_', k - 1), s%chiT_start(k))
         call emit_real(cid, 'in', idx1('grada_', k - 1), s%grada(k))
         call emit_real(cid, 'in', idx1('grada_start_', k - 1), s%grada_start(k))
         call emit_real(cid, 'in', idx1('gam_', k - 1), s%gam(k))
         call emit_real(cid, 'in', idx1('gam_start_', k - 1), s%gam_start(k))
         call emit_real(cid, 'in', idx1('gamma1_', k - 1), s%gamma1(k))
         call emit_real(cid, 'in', idx1('dgamma1_dlnd_', k - 1), s%d_eos_dlnd(i_gamma1, k))
         call emit_real(cid, 'in', idx1('dgamma1_dlnT_', k - 1), s%d_eos_dlnT(i_gamma1, k))
         call emit_real(cid, 'in', idx1('eos_frac_PC_', k - 1), s%eos_frac_PC(k))
         call emit_real(cid, 'in', idx1('phase_', k - 1), s%phase(k))
         call emit_real(cid, 'in', idx1('phase_start_', k - 1), s%phase_start(k))
         call emit_real(cid, 'in', idx1('lat_t_', k - 1), s%latent_ddlnT(k))
         call emit_real(cid, 'in', idx1('lat_t_start_', k - 1), s%latent_ddlnT_start(k))
         call emit_real(cid, 'in', idx1('lat_r_', k - 1), s%latent_ddlnRho(k))
         call emit_real(cid, 'in', idx1('lat_r_start_', k - 1), s%latent_ddlnRho_start(k))
         call emit_real(cid, 'in', idx1('opacity_', k - 1), s%opacity(k))
         call emit_real(cid, 'in', idx1('dop_dlnd_', k - 1), s%d_opacity_dlnd(k))
         call emit_real(cid, 'in', idx1('dop_dlnT_', k - 1), s%d_opacity_dlnT(k))
         call emit_real(cid, 'in', idx1('gradT_', k - 1), s%gradT(k))
         call emit_real(cid, 'in', idx1('gradr_', k - 1), s%gradr(k))
         call emit_real(cid, 'in', idx1('dE_dRho_fp_', k - 1), s%dE_dRho_for_partials(k))
         call emit_real(cid, 'in', idx1('Cv_fp_', k - 1), s%Cv_for_partials(k))
         call emit_real(cid, 'in', idx1('dS_dRho_fp_', k - 1), s%dS_dRho_for_partials(k))
         call emit_real(cid, 'in', idx1('dS_dT_fp_', k - 1), s%dS_dT_for_partials(k))
         call emit_real(cid, 'in', idx1('chiRho_fp_', k - 1), s%chiRho_for_partials(k))
         call emit_real(cid, 'in', idx1('chiT_fp_', k - 1), s%chiT_for_partials(k))
         call emit_real(cid, 'in', idx1('dlne_dlnd_', k - 1), s%d_eos_dlnd(i_lnE, k))
         call emit_real(cid, 'in', idx1('dlne_dlnT_', k - 1), s%d_eos_dlnT(i_lnE, k))
         call emit_real(cid, 'in', idx1('dlns_dlnd_', k - 1), s%d_eos_dlnd(i_lnS, k))
         call emit_real(cid, 'in', idx1('dlns_dlnT_', k - 1), s%d_eos_dlnT(i_lnS, k))
         call emit_real(cid, 'in', idx1('dchir_dlnd_', k - 1), s%d_eos_dlnd(i_chiRho, k))
         call emit_real(cid, 'in', idx1('dchir_dlnT_', k - 1), s%d_eos_dlnT(i_chiRho, k))
         call emit_real(cid, 'in', idx1('dchit_dlnd_', k - 1), s%d_eos_dlnd(i_chiT, k))
         call emit_real(cid, 'in', idx1('dchit_dlnT_', k - 1), s%d_eos_dlnT(i_chiT, k))
         call emit_real(cid, 'in', idx1('dcp_dlnd_', k - 1), s%d_eos_dlnd(i_Cp, k))
         call emit_real(cid, 'in', idx1('dcp_dlnT_', k - 1), s%d_eos_dlnT(i_Cp, k))
         call emit_real(cid, 'in', idx1('dga_dlnd_', k - 1), s%d_eos_dlnd(i_grad_ad, k))
         call emit_real(cid, 'in', idx1('dga_dlnT_', k - 1), s%d_eos_dlnT(i_grad_ad, k))
         call emit_real(cid, 'in', idx1('dlatt_dlnd_', k - 1), s%d_eos_dlnd(i_latent_ddlnT, k))
         call emit_real(cid, 'in', idx1('dlatt_dlnT_', k - 1), s%d_eos_dlnT(i_latent_ddlnT, k))
         call emit_real(cid, 'in', idx1('dlatr_dlnd_', k - 1), s%d_eos_dlnd(i_latent_ddlnRho, k))
         call emit_real(cid, 'in', idx1('dlatr_dlnT_', k - 1), s%d_eos_dlnT(i_latent_ddlnRho, k))
         call emit_real(cid, 'in', idx1('eps_nuc_', k - 1), s%eps_nuc(k))
         call emit_real(cid, 'in', idx1('deps_dlnd_', k - 1), s%d_epsnuc_dlnd(k))
         call emit_real(cid, 'in', idx1('deps_dlnT_', k - 1), s%d_epsnuc_dlnT(k))
         call emit_real(cid, 'in', idx1('non_nuc_neu_', k - 1), s%non_nuc_neu(k))
         call emit_real(cid, 'in', idx1('non_nuc_neu_start_', k - 1), s%non_nuc_neu_start(k))
         call emit_real(cid, 'in', idx1('dneu_dlnd_', k - 1), s%d_nonnucneu_dlnd(k))
         call emit_real(cid, 'in', idx1('dneu_dlnT_', k - 1), s%d_nonnucneu_dlnT(k))
         call emit_real(cid, 'in', idx1('mlt_vc_', k - 1), s%mlt_vc(k))
         call emit_real(cid, 'in', idx1('mlt_vc_old_', k - 1), s%mlt_vc_old(k))
         call emit_real(cid, 'in', idx1('sig_', k - 1), s%sig(k))
         call emit_real(cid, 'in', idx1('pvsc_start_', k - 1), s%Pvsc_start(k))
         call emit_real(cid, 'in', idx1('tau_', k - 1), s%tau(k))
         call emit_ad(cid, 'in', idx1('gradT_ad_', k - 1), s%gradT_ad(k))
         call emit_ad(cid, 'in', idx1('gradr_ad_', k - 1), s%gradr_ad(k))
         call emit_ad(cid, 'in', idx1('mlt_vc_ad_', k - 1), s%mlt_vc_ad(k))
         call emit_real(cid, 'in', idx1('x_scale_lnd_', k - 1), s%x_scale(s%i_lnd, k))
         call emit_real(cid, 'in', idx1('x_scale_lnT_', k - 1), s%x_scale(s%i_lnT, k))
         call emit_real(cid, 'in', idx1('x_scale_lnR_', k - 1), s%x_scale(s%i_lnR, k))
         call emit_real(cid, 'in', idx1('x_scale_lum_', k - 1), s%x_scale(s%i_lum, k))
         if (s%i_v > 0) call emit_real(cid, 'in', idx1('x_scale_v_', k - 1), s%x_scale(s%i_v, k))
         if (s%i_u > 0) call emit_real(cid, 'in', idx1('x_scale_u_', k - 1), s%x_scale(s%i_u, k))
         if (s%u_flag) then
            call emit_ad(cid, 'in', idx1('u_face_in_', k - 1), s%u_face_ad(k))
            call emit_ad(cid, 'in', idx1('P_face_in_', k - 1), s%P_face_ad(k))
            call emit_real(cid, 'in', idx1('u_face_start_', k - 1), s%u_face_start(k))
            call emit_real(cid, 'in', idx1('P_face_start_', k - 1), s%P_face_start(k))
         end if
         do j = 1, NSP
            call emit_real(cid, 'in', idx2('xa_', k - 1, j - 1), s%xa(j, k))
            call emit_real(cid, 'in', idx2('xa_start_', k - 1, j - 1), s%xa_start(j, k))
            call emit_real(cid, 'in', idx2('xa_sub_', k - 1, j - 1), s%xa_sub_xa_start(j, k))
            call emit_real(cid, 'in', idx2('d_epsnuc_dx_', k - 1, j - 1), s%d_epsnuc_dx(j, k))
            call emit_real(cid, 'in', idx2('dlne_dxa_fp_', k - 1, j - 1), s%dlnE_dxa_for_partials(j, k))
            call emit_real(cid, 'in', idx2('dlnp_dxa_fp_', k - 1, j - 1), s%dlnPeos_dxa_for_partials(j, k))
            if (with_chem) then
               call emit_real(cid, 'in', idx2('x_scale_xa_', k - 1, j - 1), s%x_scale(s%nvar_hydro + j, k))
               call emit_real(cid, 'in', idx2('dxdt_nuc_', k - 1, j - 1), s%dxdt_nuc(j, k))
               call emit_real(cid, 'in', idx2('ddxdt_drho_', k - 1, j - 1), s%d_dxdt_nuc_drho(j, k))
               call emit_real(cid, 'in', idx2('ddxdt_dt_', k - 1, j - 1), s%d_dxdt_nuc_dT(j, k))
               do jj = 1, NSP
                  call emit_real(cid, 'in', idx3('ddxdt_dx_', k - 1, j - 1, jj - 1), s%d_dxdt_nuc_dx(j, jj, k))
               end do
            end if
         end do
      end do
   end subroutine emit_star_snapshot

   subroutine emit_ad(cid, role, prefix, ad)
      character(len=*), intent(in) :: cid, role, prefix
      type(auto_diff_real_star_order1), intent(in) :: ad
      integer :: idx
      call emit_real(cid, role, trim(prefix)//'_val', ad%val)
      do idx = 1, 33
         if (transfer(ad%d1Array(idx), 0_int64) /= 0_int64 .or. (ad%d1Array(idx) /= ad%d1Array(idx))) then
            call emit_real(cid, role, idx1(trim(prefix)//'_d1_', idx - 1), ad%d1Array(idx))
         end if
      end do
   end subroutine emit_ad

   subroutine emit_zone_row(cid, role, k, iequ, nv)
      character(len=*), intent(in) :: cid, role
      integer, intent(in) :: k, iequ, nv
      integer :: j
      call emit_real(cid, role, idx2('equ_', k - 1, iequ - 1), s%equ(iequ, k))
      do j = 1, nv
         call emit_real(cid, role, idx3('lblk_', k - 1, iequ - 1, j - 1), s%lblk(iequ, j, k))
         call emit_real(cid, role, idx3('dblk_', k - 1, iequ - 1, j - 1), s%dblk(iequ, j, k))
         call emit_real(cid, role, idx3('ublk_', k - 1, iequ - 1, j - 1), s%ublk(iequ, j, k))
      end do
   end subroutine emit_zone_row

   subroutine emit_rti_and_alpha_cases()
      integer :: k, nv, call_err
      ! Case 1: set_dPdr_dRhodr_info + set_RTI_mixing_info (shock scan + boost + center nondecreasing + minsd/maxsd)
      call reset_base_star(5, .true., .false., .true., .false., .false.)
      s%RTI_A = 1.0d-3; s%RTI_B = 2.5d0; s%RTI_C = 0.08d0; s%RTI_D = 3.0d0
      s%RTI_max_alpha = 0.5d0; s%RTI_C_X_factor = 0d0
      s%RTI_min_dm_behind_shock_for_full_on = 0.05d0
      s%RTI_log_max_boost = 0.5d0; s%RTI_m_full_boost = 0.3d0; s%RTI_m_no_boost = 0.7d0
      s%RTI_dm_for_center_eta_nondecreasing = 0.3d0
      s%alpha_RTI(1:5) = [0.05d0, 0.2d0, 0.5d0, 0.35d0, 0.1d0]
      s%alpha_RTI_start(1:5) = [0.04d0, 0.15d0, 0.6d0, 0.3d0, 0.05d0]
      s%u(1:5) = [0.1d0, 2.5d0, 0.4d0, 0.2d0, 0.1d0] * s%csound(1:5)
      s%dPdr_dRhodr_info(1) = -1d0 ! trigger fresh eval
      call_err = 0
      call set_dPdr_dRhodr_info(s, call_err)
      call emit_int('rti_mix_and_dpdr_normal', 'out', 'dpdr_ierr', call_err)
      call set_RTI_mixing_info(s, call_err)
      call emit_int('rti_mix_and_dpdr_normal', 'out', 'mix_ierr', call_err)
      do k = 1, 5
         call emit_real('rti_mix_and_dpdr_normal', 'in', idx1('r_', k - 1), s%r(k))
         call emit_real('rti_mix_and_dpdr_normal', 'in', idx1('rmid_', k - 1), s%rmid(k))
         call emit_real('rti_mix_and_dpdr_normal', 'in', idx1('rho_', k - 1), s%rho(k))
         call emit_real('rti_mix_and_dpdr_normal', 'in', idx1('Peos_', k - 1), s%Peos(k))
         call emit_real('rti_mix_and_dpdr_normal', 'in', idx1('csound_', k - 1), s%csound(k))
         call emit_real('rti_mix_and_dpdr_normal', 'in', idx1('dm_', k - 1), s%dm(k))
         call emit_real('rti_mix_and_dpdr_normal', 'in', idx1('dq_', k - 1), s%dq(k))
         call emit_real('rti_mix_and_dpdr_normal', 'in', idx1('m_', k - 1), s%m(k))
         call emit_real('rti_mix_and_dpdr_normal', 'in', idx1('q_', k - 1), s%q(k))
         call emit_real('rti_mix_and_dpdr_normal', 'in', idx1('u_', k - 1), s%u(k))
         call emit_real('rti_mix_and_dpdr_normal', 'in', idx1('alpha_RTI_', k - 1), s%alpha_RTI(k))
         call emit_real('rti_mix_and_dpdr_normal', 'out', idx1('dPdr_info_', k - 1), s%dPdr_info(k))
         call emit_real('rti_mix_and_dpdr_normal', 'out', idx1('dRhodr_info_', k - 1), s%dRhodr_info(k))
         call emit_real('rti_mix_and_dpdr_normal', 'out', idx1('dPdr_dRhodr_info_', k - 1), s%dPdr_dRhodr_info(k))
         call emit_real('rti_mix_and_dpdr_normal', 'out', idx1('eta_RTI_', k - 1), s%eta_RTI(k))
         call emit_real('rti_mix_and_dpdr_normal', 'out', idx1('etamid_RTI_', k - 1), s%etamid_RTI(k))
         call emit_real('rti_mix_and_dpdr_normal', 'out', idx1('boost_eta_', k - 1), s%boost_for_eta_RTI(k))
         call emit_real('rti_mix_and_dpdr_normal', 'out', idx1('sig_RTI_', k - 1), s%sig_RTI(k))
         call emit_real('rti_mix_and_dpdr_normal', 'out', idx1('sigmid_RTI_', k - 1), s%sigmid_RTI(k))
      end do

      ! Case 2: do1_dalpha_RTI_dt_eqn across k=1,3,5 with a_00 == RTI_max_alpha boundary at k=3
      nv = s%nvar_hydro
      s%dxh_alpha_RTI(1:5) = [0.01d0, 0.05d0, 0.1d0, -0.05d0, 0.05d0]
      s%alpha_RTI_diffusion_factor = 0.7d0
      s%alpha_RTI_src_min_q = 0.0d0; s%alpha_RTI_src_max_q = 1.0d0
      s%dPdr_dRhodr_info(1:5) = [-1.0d-4, -2.0d-4, -3.0d-4, 1.0d-4, -5.0d-4]
      s%x_scale(s%i_alpha_RTI, 1) = pos_inf()
      s%x_scale(s%i_alpha_RTI, 2) = neg_inf()
      s%x_scale(s%i_alpha_RTI, 3) = 2.0d0 * s%dt
      s%x_scale(s%i_alpha_RTI, 4) = nan_q() ! NaN x_scale -> maxsd(1.0, NaN) = 1.0 (#108)
      s%x_scale(s%i_alpha_RTI, 5) = neg_zero()
      call emit_int('alpha_rti_eqn', 'in', 'nvar', nv)
      call emit_int('alpha_rti_eqn', 'in', 'i_equ', s%i_dalpha_RTI_dt - 1)
      call emit_real('alpha_rti_eqn', 'in', 'dt', s%dt)
      do k = 1, 5
         call emit_real('alpha_rti_eqn', 'in', idx1('alpha_', k - 1), s%alpha_RTI(k))
         call emit_real('alpha_rti_eqn', 'in', idx1('alpha_start_', k - 1), s%alpha_RTI_start(k))
         call emit_real('alpha_rti_eqn', 'in', idx1('dxh_alpha_', k - 1), s%dxh_alpha_RTI(k))
         call emit_real('alpha_rti_eqn', 'in', idx1('r_start_', k - 1), s%r_start(k))
         call emit_real('alpha_rti_eqn', 'in', idx1('csound_start_', k - 1), s%csound_start(k))
         call emit_real('alpha_rti_eqn', 'in', idx1('sig_RTI_', k - 1), s%sig_RTI(k))
         call emit_real('alpha_rti_eqn', 'in', idx1('x_scale_a_', k - 1), s%x_scale(s%i_alpha_RTI, k))
         call emit_real('alpha_rti_eqn', 'in', idx1('dpdr_drhodr_', k - 1), s%dPdr_dRhodr_info(k))
      end do
      do k = 1, 5
         call do1_dalpha_RTI_dt_eqn(s, k, nv, call_err)
         call emit_int('alpha_rti_eqn', 'out', idx1('ierr_', k - 1), call_err)
         call emit_real('alpha_rti_eqn', 'out', idx1('source_minus_', k - 1), s%source_minus_alpha_RTI(k))
         call emit_real('alpha_rti_eqn', 'out', idx1('source_plus_', k - 1), s%source_plus_alpha_RTI(k))
         call emit_zone_row('alpha_rti_eqn', 'out', k, s%i_dalpha_RTI_dt, nv)
      end do

      ! Case 3: DECISIONS #108 NaN/+-Inf/+-0 minsd/maxsd in set_dPdr_dRhodr_info & set_RTI_mixing_info
      s%Peos(3) = nan_q()
      s%dPdr_dRhodr_info(1) = -1d0
      call set_dPdr_dRhodr_info(s, call_err)
      do k = 1, 5
         call emit_real('rti_nan_edges', 'out', idx1('dpdr_drhodr_', k - 1), s%dPdr_dRhodr_info(k))
      end do

      call reset_base_star(5, .true., .false., .true., .false., .false.)
      s%RTI_C = 1.0d0; s%RTI_m_no_boost = 0d0; s%RTI_m_full_boost = 0d0
      s%RTI_min_dm_behind_shock_for_full_on = 1d-99
      s%RTI_dm_for_center_eta_nondecreasing = 10.0d0
      s%u(1:5) = 0d0
      s%alpha_RTI(1:5) = [0.2d0, neg_zero(), pos_inf(), neg_inf(), nan_q()]
      s%csound(1:5) = 1.0d0
      s%csound_face(1:5) = 1.0d0
      call set_RTI_mixing_info(s, call_err)
      call emit_int('rti_mix_edge_matrix', 'out', 'mix_ierr', call_err)
      do k = 1, 5
         call emit_real('rti_mix_edge_matrix', 'out', idx1('etamid_', k - 1), s%etamid_RTI(k))
      end do
   end subroutine emit_rti_and_alpha_cases

   subroutine emit_chem_and_xscale_cases()
      integer :: k, j, jj, nv, call_err
      call reset_base_star(4, .false., .false., .false., .false., .true.)
      nv = s%nvar_total
      s%do_burn = .true.; s%do_mix = .true.; s%mix_factor = 2.0d0
      s%sig(1:4) = [0d0, 1.0d22, 2.0d22, 1.5d22]
      do k = 1, 4
         do j = 1, NSP
            s%xa(j, k) = s%xa_start(j, k) + merge(1d-5, -1d-5, mod(j, 2) == 1)
            s%xa_sub_xa_start(j, k) = s%xa(j, k) - s%xa_start(j, k)
            s%dxdt_nuc(j, k) = -1.0d-14 * real(j, dp) * real(k, dp)
            s%d_dxdt_nuc_drho(j, k) = 2.0d-14 * real(j, dp)
            s%d_dxdt_nuc_dT(j, k) = -5.0d-14 * real(j, dp)
            do jj = 1, NSP
               s%d_dxdt_nuc_dx(j, jj, k) = -1.0d-15 * real(j + jj, dp)
            end do
         end do
      end do
      call set_dxdt_mix(s)
      s%min_chem_eqn_scale = 1.0d-10
      call emit_star_snapshot('chem_coupled', .true.)
      ! Case 1: coupled burn
      do k = 1, 4
         call do1_chem_eqns(s, k, nv, call_err)
         call emit_int('chem_coupled', 'out', idx1('ierr_', k - 1), call_err)
         do j = 1, NSP
            call emit_zone_row('chem_coupled', 'out', k, s%nvar_hydro + j, nv)
         end do
      end do
      ! Case 2: op_split_burn active at k=3 (residual skips dxdt_nuc; Jacobian keeps do_burn terms)
      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%op_split_burn = .true.; s%op_split_burn_min_T = s%T_start(3) * 0.99d0
      call do1_chem_eqns(s, 3, nv, call_err)
      call emit_real('chem_op_split_k3', 'in', 'T_start_2', s%T_start(3))
      call emit_real('chem_op_split_k3', 'in', 'op_split_min_T', s%op_split_burn_min_T)
      do j = 1, NSP
         call emit_zone_row('chem_op_split_k3', 'out', 3, s%nvar_hydro + j, nv)
      end do
      ! Case 3: NaN/+-Inf/+-0 x_scale -> f_max_mesa(x_scale/dt, min_chem_eqn_scale)
      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%op_split_burn = .false.
      s%min_chem_eqn_scale = 0.25d0
      s%x_scale(s%nvar_hydro + 1, 2) = nan_q()
      s%x_scale(s%nvar_hydro + 2, 2) = pos_inf()
      s%x_scale(s%nvar_hydro + 3, 2) = neg_inf()
      s%x_scale(s%nvar_hydro + 4, 2) = neg_zero()
      s%x_scale(s%nvar_hydro + 5, 2) = 0d0
      call do1_chem_eqns(s, 2, nv, call_err)
      do j = 1, 5
         call emit_zone_row('chem_nan_xscale_k2', 'out', 2, s%nvar_hydro + j, nv)
      end do

      ! Case 4: set_xscale_info with NaN/+-Inf/+-0 xh_start & xa_start (#108 solver_support.o:0xb351,0xb3b6)
      s%xh_start(s%i_lnd, 1) = nan_q()
      s%xh_start(s%i_lnd, 2) = pos_inf()
      s%xh_start(s%i_lnd, 3) = neg_inf()
      s%xh_start(s%i_lnd, 4) = neg_zero()
      s%xa_start(1, 2) = nan_q()
      s%xa_start(2, 2) = pos_inf()
      s%xa_start(3, 2) = neg_inf()
      s%xa_start(4, 2) = neg_zero()
      s%xa_scale = 1.0d-2
      call set_xscale_info(s, nv, call_err)
      call emit_int('xscale_nan', 'out', 'ierr', call_err)
      do k = 1, 4
         call emit_real('xscale_nan', 'out', idx1('x_scale_lnd_', k - 1), s%x_scale(s%i_lnd, k))
         call emit_real('xscale_nan', 'out', idx1('x_scale_xa_', k - 1), s%x_scale(s%nvar_hydro + k, 2))
      end do
   end subroutine emit_chem_and_xscale_cases

   subroutine emit_temperature_cases()
      integer :: k, nv, call_err
      call reset_base_star(4, .false., .false., .false., .false., .false.)
      nv = s%nvar_hydro
      call emit_int('temp_cases', 'in', 'nvar', nv)
      do k = 1, 4
         call emit_real('temp_cases', 'in', idx1('lnd_', k - 1), s%lnd(k))
         call emit_real('temp_cases', 'in', idx1('rho_', k - 1), s%rho(k))
         call emit_real('temp_cases', 'in', idx1('lnT_', k - 1), s%lnT(k))
         call emit_real('temp_cases', 'in', idx1('T_', k - 1), s%T(k))
         call emit_real('temp_cases', 'in', idx1('lnR_', k - 1), s%lnR(k))
         call emit_real('temp_cases', 'in', idx1('r_', k - 1), s%r(k))
         call emit_real('temp_cases', 'in', idx1('L_', k - 1), s%L(k))
         call emit_real('temp_cases', 'in', idx1('Peos_', k - 1), s%Peos(k))
         call emit_real('temp_cases', 'in', idx1('Peos_start_', k - 1), s%Peos_start(k))
         call emit_real('temp_cases', 'in', idx1('lnPeos_', k - 1), s%lnPeos(k))
         call emit_real('temp_cases', 'in', idx1('chiRho_fp_', k - 1), s%chiRho_for_partials(k))
         call emit_real('temp_cases', 'in', idx1('chiT_fp_', k - 1), s%chiT_for_partials(k))
         call emit_real('temp_cases', 'in', idx1('opacity_', k - 1), s%opacity(k))
         call emit_real('temp_cases', 'in', idx1('dop_dlnd_', k - 1), s%d_opacity_dlnd(k))
         call emit_real('temp_cases', 'in', idx1('dop_dlnT_', k - 1), s%d_opacity_dlnT(k))
         call emit_real('temp_cases', 'in', idx1('energy_start_', k - 1), s%energy_start(k))
         call emit_real('temp_cases', 'in', idx1('rho_start_', k - 1), s%rho_start(k))
         call emit_real('temp_cases', 'in', idx1('dm_', k - 1), s%dm(k))
         call emit_real('temp_cases', 'in', idx1('dm_bar_', k - 1), s%dm_bar(k))
         call emit_real('temp_cases', 'in', idx1('dq_', k - 1), s%dq(k))
         call emit_real('temp_cases', 'in', idx1('m_grav_', k - 1), s%m_grav(k))
         call emit_real('temp_cases', 'in', idx1('gradT_', k - 1), s%gradT(k))
         call emit_real('temp_cases', 'in', idx1('gradr_', k - 1), s%gradr(k))
         call emit_ad('temp_cases', 'in', idx1('gradT_ad_', k - 1), s%gradT_ad(k))
         call emit_ad('temp_cases', 'in', idx1('gradr_ad_', k - 1), s%gradr_ad(k))
      end do

      ! 1) do1_dlnT_dm_eqn standard + velocity time centering
      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%using_velocity_time_centering = .false.
      call do1_dlnT_dm_eqn(s, 3, nv, call_err)
      call emit_int('temp_dlnt_dm_std', 'out', 'ierr', call_err)
      call emit_zone_row('temp_dlnt_dm_std', 'out', 3, s%i_equL, nv)

      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%using_velocity_time_centering = .true.
      s%Peos_start(2) = s%Peos(2) * 0.98d0; s%Peos_start(3) = s%Peos(3) * 1.02d0
      call do1_dlnT_dm_eqn(s, 3, nv, call_err)
      call emit_zone_row('temp_dlnt_dm_tc', 'out', 3, s%i_equL, nv)

      ! 2) do1_gradT_eqn
      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%use_gradT_actual_vs_gradT_MLT_for_T_gradient_eqn = .true.
      call do1_gradT_eqn(s, 3, nv, call_err)
      call emit_zone_row('temp_gradt', 'out', 3, s%i_equL, nv)
      s%use_gradT_actual_vs_gradT_MLT_for_T_gradient_eqn = .false.

      ! 3) do1_alt_dlnT_dm_eqn (plain + flux limiting + convective Lrad branch)
      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%use_dPrad_dm_form_of_T_gradient_eqn = .true.
      s%use_flux_limiting_with_dPrad_dm_form = .false.
      s%mixing_type(3) = convective_mixing
      s%gradr(3) = 0.5d0; s%gradT(3) = 0.35d0
      s%gradr_ad(3) = 0.5d0; s%gradT_ad(3) = 0.35d0
      call do1_alt_dlnT_dm_eqn(s, 3, nv, call_err)
      call emit_zone_row('temp_alt_dprad_plain', 'out', 3, s%i_equL, nv)

      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%use_flux_limiting_with_dPrad_dm_form = .true.
      call do1_alt_dlnT_dm_eqn(s, 3, nv, call_err)
      call emit_real('temp_alt_dprad_flx', 'out', 'flux_limit_R_2', s%flux_limit_R(3))
      call emit_real('temp_alt_dprad_flx', 'out', 'flux_limit_lambda_2', s%flux_limit_lambda(3))
      call emit_zone_row('temp_alt_dprad_flx', 'out', 3, s%i_equL, nv)

      ! 4) set_RSP_Lsurf_BC (normal & NaN maxval(L_start) edge)
      s%use_dPrad_dm_form_of_T_gradient_eqn = .false.
      s%use_RSP_L_eqn_outer_BC = .true.
      s%RSP2_Lsurf_factor = 1.25d0
      s%using_velocity_time_centering = .false.
      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%L_start(1:4) = [-2d33, -1d33, -5d32, -3d33]
      call do1_dlnT_dm_eqn(s, 1, nv, call_err)
      call emit_int('temp_rsp_lsurf_neg', 'out', 'ierr', call_err)
      call emit_zone_row('temp_rsp_lsurf_neg', 'out', 1, s%i_equL, nv)

      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%L_start(1:4) = [nan_q(), 2.5d33, 1.0d33, 0.5d33]
      call do1_dlnT_dm_eqn(s, 1, nv, call_err)
      call emit_int('temp_rsp_lsurf_nan1', 'out', 'ierr', call_err)
      call emit_zone_row('temp_rsp_lsurf_nan1', 'out', 1, s%i_equL, nv)

      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%L_start(1:4) = [neg_zero(), 0d0, neg_inf(), pos_inf()]
      call do1_dlnT_dm_eqn(s, 1, nv, call_err)
      call emit_int('temp_rsp_lsurf_inf_zero', 'out', 'ierr', call_err)
      call emit_zone_row('temp_rsp_lsurf_inf_zero', 'out', 1, s%i_equL, nv)

      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%L_start(1:4) = [neg_zero(), neg_zero(), neg_zero(), neg_zero()]
      call do1_dlnT_dm_eqn(s, 1, nv, call_err)
      call emit_int('temp_rsp_lsurf_negzero', 'out', 'ierr', call_err)
      call emit_zone_row('temp_rsp_lsurf_negzero', 'out', 1, s%i_equL, nv)

      ! Bad resid%val (NaN L(1)) with positive finite L_start (finite partials):
      ! store_partials resets ierr = 0 (#1269 r2 item 4).
      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%L_start(1:4) = [2.0d33, 1.0d33, 0.5d33, 0.25d33]
      s%L(1) = nan_q()
      call do1_dlnT_dm_eqn(s, 1, nv, call_err)
      call emit_int('temp_rsp_lsurf_bad_val_ok_partials', 'out', 'ierr', call_err)
      call emit_zone_row('temp_rsp_lsurf_bad_val_ok_partials', 'out', 1, s%i_equL, nv)

      ! Finite resid%val with bad partial (-Inf d_d00(i_lnT) from 4*T^4 overflow
      ! while T^4 stays finite): store_partials catches d_d00 -> ierr = -1
      ! (#1269 r2 item 4).
      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%r(1) = 1.0d0
      s%lnR(1) = 0.0d0
      s%L_start(1:4) = [1.0d305, 1.0d305, 1.0d305, 1.0d305]
      s%L(1) = 0.0d0
      s%lnT(1) = 177.2d0
      s%T(1) = math_exp(177.2d0)
      call do1_dlnT_dm_eqn(s, 1, nv, call_err)
      call emit_int('temp_rsp_lsurf_ok_val_bad_partials', 'out', 'ierr', call_err)
      call emit_zone_row('temp_rsp_lsurf_ok_val_bad_partials', 'out', 1, s%i_equL, nv)
   end subroutine emit_temperature_cases

   subroutine emit_momentum_and_riemann_cases()
      integer :: k, nv, call_err
      type(auto_diff_real_star_order1) :: P_bc_ad, Ptot_ad
      real(dp) :: d_Ptot_dxa(NSP)

      ! --- Hydrostatic / v_flag momentum + #933 surf drag ---
      call reset_base_star(4, .false., .true., .false., .false., .false.)
      nv = s%nvar_hydro
      s%v(1:4) = [-1.5d5, -1.2d5, -8.0d4, -4.0d4]
      s%v_start(1:4) = [-1.0d5, -0.9d5, -6.0d4, -2.0d4]
      s%dxh_v(1:4) = s%v(1:4) - s%v_start(1:4)
      s%dxh_lnR(1:4) = [1d-4, 2d-4, 1.5d-4, 5d-5]
      s%drag_coefficient = 0.35d0; s%min_q_for_drag = 0.0d0
      s%velocity_logT_lower_bound = 5.0d0
      s%mlt_Pturb_factor = 0.7d0
      s%mlt_vc_old(1:4) = [1.0d5, 1.2d5, 1.5d5, 0.8d5]
      s%use_Pvsc_art_visc = .true.; s%Pvsc_cq = 2.0d0
      s%Pvsc_start(1:4) = [1.0d6, 2.0d7, 3.0d8, 4.0d9]
      s%xh_old(s%i_lnT, 3) = 4.5d0 * ln10 ! triggers local_v_flag = .false. at k=3
      call emit_star_snapshot('mom_vflag', .false.)
      call do1_momentum_eqn(s, 2, nv, call_err)
      call emit_real('mom_vflag', 'out', 'dvdt_drag_1', s%dvdt_drag(2))
      call emit_zone_row('mom_vflag', 'out', 2, s%i_dv_dt, nv)
      call do1_momentum_eqn(s, 3, nv, call_err)
      call emit_real('mom_vflag_local_false', 'out', 'dvdt_drag_2', s%dvdt_drag(3))
      call emit_zone_row('mom_vflag_local_false', 'out', 3, s%i_dv_dt, nv)
      call do1_radius_eqn(s, 2, nv, call_err)
      call emit_zone_row('mom_radius_eqn', 'out', 2, s%i_dlnR_dt, nv)

      ! #933: surface momentum BC with fixed Psurf and drag_coefficient > 0
      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%dvdt_drag = 0d0
      P_bc_ad = 1.0d5
      call do_surf_momentum_eqn(s, P_bc_ad, nv, call_err)
      call emit_int('mom_surf_psurf_drag', 'out', 'ierr', call_err)
      call emit_real('mom_surf_psurf_drag', 'out', 'dvdt_drag_0', s%dvdt_drag(1))
      call emit_zone_row('mom_surf_psurf_drag', 'out', 1, s%i_dv_dt, nv)

      ! --- u_flag Riemann momentum & Ptot (#885, #108) ---
      call reset_base_star(4, .true., .false., .false., .false., .false.)
      nv = s%nvar_hydro
      s%u(1:4) = [-2.0d5, -1.5d5, -9.0d4, -3.0d4]
      s%u_start(1:4) = [-1.8d5, -1.4d5, -8.5d4, -2.5d4]
      s%dxh_u(1:4) = s%u(1:4) - s%u_start(1:4)
      s%using_velocity_time_centering = .true.
      s%include_P_in_velocity_time_centering = .true.
      s%P_theta_for_velocity_time_centering = 0.5d0
      s%mlt_Pturb_factor = 0.7d0
      s%mlt_vc_old(1:4) = [1.0d5, -1.2d5, 1.5d5, 0.8d5] ! negative mlt_vc_old at k=2 tests #885!
      call emit_star_snapshot('riemann_uface_and_eqns', .false.)
      call calc_Ptot_ad_tw(s, 2, .false., .false., Ptot_ad, d_Ptot_dxa, call_err)
      call emit_ad('riemann_ptot_neg_vc', 'out', 'ptot', Ptot_ad)
      call do_uface_and_Pface(s, call_err)
      call emit_int('riemann_uface_and_eqns', 'out', 'uface_ierr', call_err)
      do k = 1, 4
         call emit_ad('riemann_uface_and_eqns', 'out', idx1('u_face_', k - 1), s%u_face_ad(k))
         call emit_ad('riemann_uface_and_eqns', 'out', idx1('P_face_', k - 1), s%P_face_ad(k))
      end do
      call do1_Riemann_momentum_eqn(s, 2, nv, call_err)
      call emit_zone_row('riemann_uface_and_eqns', 'out', 2, s%i_du_dt, nv)
      P_bc_ad = s%Peos(1)
      call do_surf_Riemann_dudt_eqn(s, P_bc_ad, nv, call_err)
      call emit_zone_row('riemann_uface_and_eqns', 'out', 1, s%i_du_dt, nv)

      ! NaN/+-Inf/+-0 u_start -> hydro_riemann.o:0xb66 maxsd(csound_start, abs(u_start))
      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%u_start(2) = neg_zero()
      s%csound_start(2) = 0d0
      call do1_Riemann_momentum_eqn(s, 2, nv, call_err)
      call emit_int('riemann_edge_ustart', 'out', 'ierr_nz', call_err)
      call emit_zone_row('riemann_edge_ustart', 'out', 2, s%i_du_dt, nv)

      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%u_start(3) = nan_q()
      call do1_Riemann_momentum_eqn(s, 3, nv, call_err)
      call emit_int('riemann_nan_ustart', 'out', 'ierr', call_err)
      call emit_zone_row('riemann_nan_ustart', 'out', 3, s%i_du_dt, nv)

      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%u_start(4) = neg_inf()
      call do1_Riemann_momentum_eqn(s, 4, nv, call_err)
      call emit_int('riemann_neginf_ustart', 'out', 'ierr', call_err)
      call emit_zone_row('riemann_neginf_ustart', 'out', 4, s%i_du_dt, nv)
   end subroutine emit_momentum_and_riemann_cases

   subroutine emit_energy_and_tdc_cases()
      integer :: k, nv, call_err
      real(dp) :: scal
      type(auto_diff_real_star_order1) :: eq_face, uq_v, uq_u

      ! 1) v_flag dedt + simple_PdV + mlt_Pturb + dedt_eqn_r_scale minsd + NaN (#108)
      call reset_base_star(4, .false., .true., .false., .false., .false.)
      nv = s%nvar_hydro
      s%v(1:4) = [-1.5d5, -1.2d5, -8.0d4, -4.0d4]
      s%v_start(1:4) = [-1.0d5, -0.9d5, -6.0d4, -2.0d4]
      s%using_velocity_time_centering = .true.
      s%include_P_in_velocity_time_centering = .true.
      s%include_L_in_velocity_time_centering = .true.
      s%use_P_d_1_div_rho_form_of_work_when_time_centering_velocity = .true.
      s%mlt_Pturb_factor = 0.7d0
      s%mlt_vc_old(1:4) = [1.0d5, 1.2d5, 1.5d5, 0.8d5]
      s%use_Pvsc_art_visc = .true.; s%Pvsc_cq = 2.0d0
      s%Pvsc_start(1:4) = [1.0d6, 2.0d7, 3.0d8, 4.0d9]
      s%dedt_eqn_r_scale = 2.0d0
      s%energy_eqn_option = 'dedt'; s%eps_grav_form_for_energy_eqn = .false.
      call set_hydro_vars( &
         s, 1, 4, .false., .true., .true., .true., .true., .true., .true., &
         .true., .true., .true., .true., .true., .true., .true., call_err)
      if (call_err /= 0) stop 'set_hydro_vars basic energy_vflag_simple_pdv failed'
      call emit_star_snapshot('energy_vflag_simple_pdv', .false.)
      call set_energy_eqn_scal(s, 2, scal, call_err)
      call emit_real('energy_vflag_simple_pdv', 'out', 'scal_1', scal)
      call do1_energy_eqn(s, 2, .false., nv, call_err)
      call emit_int('energy_vflag_simple_pdv', 'out', 'ierr', call_err)
      call emit_real('energy_vflag_simple_pdv', 'out', 'ergs_error_1', s%ergs_error(2))
      call emit_zone_row('energy_vflag_simple_pdv', 'out', 2, s%i_dlnE_dt, nv)

      ! NaN / +Inf / -Inf / -0.0 dedt_eqn_r_scale -> star_utils.o:0x3da2 minsd(r_scale_expr, scal)
      s%dedt_eqn_r_scale = nan_q()
      call set_energy_eqn_scal(s, 2, scal, call_err)
      call emit_real('energy_scal_nan_rscale', 'out', 'scal_1', scal)
      s%dedt_eqn_r_scale = pos_inf()
      call set_energy_eqn_scal(s, 2, scal, call_err)
      call emit_real('energy_scal_posinf_rscale', 'out', 'scal_1', scal)
      s%dedt_eqn_r_scale = neg_inf()
      call set_energy_eqn_scal(s, 2, scal, call_err)
      call emit_real('energy_scal_neginf_rscale', 'out', 'scal_1', scal)
      s%dedt_eqn_r_scale = neg_zero()
      call set_energy_eqn_scal(s, 2, scal, call_err)
      call emit_real('energy_scal_negzero_rscale', 'out', 'scal_1', scal)

      ! 2) u_flag + simple_PdV (#623 item 3)
      call reset_base_star(4, .true., .false., .false., .false., .false.)
      nv = s%nvar_hydro
      s%u(1:4) = [-2.0d5, -1.5d5, -9.0d4, -3.0d4]
      s%u_start(1:4) = [-1.8d5, -1.4d5, -8.5d4, -2.5d4]
      s%dxh_u(1:4) = s%u(1:4) - s%u_start(1:4)
      s%using_velocity_time_centering = .true.
      s%include_P_in_velocity_time_centering = .true.
      s%use_P_d_1_div_rho_form_of_work_when_time_centering_velocity = .true.
      call set_hydro_vars( &
         s, 1, 4, .false., .true., .true., .true., .true., .true., .true., &
         .true., .true., .true., .true., .true., .true., .true., call_err)
      if (call_err /= 0) stop 'set_hydro_vars basic energy_uflag_simple_pdv failed'
      call do_uface_and_Pface(s, call_err)
      s%u_face_start(1:4) = s%u_face_ad(1:4)%val * 0.95d0
      s%P_face_start(1:4) = s%P_face_ad(1:4)%val * 0.95d0
      call emit_star_snapshot('energy_uflag_simple_pdv', .false.)
      call do1_energy_eqn(s, 2, .false., nv, call_err)
      call emit_int('energy_uflag_simple_pdv', 'out', 'ierr', call_err)
      call emit_zone_row('energy_uflag_simple_pdv', 'out', 2, s%i_dlnE_dt, nv)

      ! 3) hydrostatic eps_grav_form (#623 item 1 -dwork_dm)
      call reset_base_star(4, .false., .false., .false., .false., .false.)
      nv = s%nvar_hydro
      s%energy_eqn_option = 'eps_grav'; s%eps_grav_form_for_energy_eqn = .true.
      s%lnd(2) = s%lnd(2) + 1d-3; s%lnT(2) = s%lnT(2) - 5d-4
      call set_hydro_vars( &
         s, 1, 4, .true., .false., .true., .false., .false., .false., .false., &
         .true., .true., .true., .true., .true., .true., .false., ierr)
      call emit_star_snapshot('energy_hydrostatic_eps_grav', .false.)
      call do1_energy_eqn(s, 2, .false., nv, call_err)
      call emit_int('energy_hydrostatic_eps_grav', 'out', 'ierr', call_err)
      call emit_real('energy_hydrostatic_eps_grav', 'out', 'dwork_dm_1', s%dwork_dm(2))
      call emit_zone_row('energy_hydrostatic_eps_grav', 'out', 2, s%i_dlnE_dt, nv)

      ! 4) RTI_diffusion emin_start minsd (#108 hydro_energy.o:0x49b4-0x49c0)
      call reset_base_star(4, .false., .true., .true., .false., .false.)
      nv = s%nvar_hydro
      s%alpha_RTI(1:4) = [0.1d0, 0.2d0, 0.1d0, 0.05d0]
      s%sig_RTI(1:4) = [0d0, 1d20, 2d20, 1d20]
      s%dedt_RTI_diffusion_factor = 1.0d0
      s%RTI_energy_floor = 0.5d0 * s%energy_start(2)
      call set_xscale_info(s, nv, call_err)
      if (call_err /= 0) stop 'set_xscale_info energy_rti_emin_nan failed'
      call emit_star_snapshot('energy_rti_emin_nan', .false.)
      s%energy_start(3) = nan_q() ! NaN is energy_start(k+1), first operand in minsd!
      call do1_energy_eqn(s, 2, .false., nv, call_err)
      call emit_int('energy_rti_emin_nan', 'out', 'ierr', call_err)
      call emit_real('energy_rti_emin_nan', 'out', 'dedt_RTI_1', s%dedt_RTI(2))
      call emit_zone_row('energy_rti_emin_nan', 'out', 2, s%i_dlnE_dt, nv)

      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%energy_start(3) = pos_inf()
      call do1_energy_eqn(s, 2, .false., nv, call_err)
      call emit_real('energy_rti_emin_posinf', 'out', 'dedt_RTI_1', s%dedt_RTI(2))

      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%energy_start(3) = neg_zero()
      call do1_energy_eqn(s, 2, .false., nv, call_err)
      call emit_real('energy_rti_emin_negzero', 'out', 'dedt_RTI_1', s%dedt_RTI(2))

      ! 5) TDC viscosity (set_viscosity_vars_TDC + compute_tdc_Eq_div_w_face + Uq)
      call reset_base_star(4, .false., .true., .false., .false., .false.)
      s%MLT_option = 'TDC'
      s%TDC_alpha_M = 0.5d0
      s%TDC_include_eturb_in_energy_equation = .true.
      s%using_velocity_time_centering = .true.
      s%v(1:4) = [-1.5d5, -1.2d5, -8.0d4, -4.0d4]
      s%v_start(1:4) = [-1.0d5, -0.9d5, -6.0d4, -2.0d4]
      call set_hydro_vars( &
         s, 1, 4, .false., .true., .true., .true., .true., .true., .true., &
         .true., .true., .true., .true., .true., .true., .true., call_err)
      if (call_err /= 0) stop 'set_hydro_vars basic tdc_visc_vflag failed'
      s%have_mlt_vc = .true.
      do k = 1, 4
         s%mlt_vc(k) = 1.2d5 * real(k, dp)
         s%mlt_vc_old(k) = s%mlt_vc(k)
         s%mlt_vc_ad(k) = s%mlt_vc(k)
      end do
      call emit_star_snapshot('tdc_visc_vflag', .false.)
      call set_viscosity_vars_TDC(s, call_err)
      call emit_int('tdc_visc_vflag', 'out', 'ierr', call_err)
      eq_face = compute_tdc_Eq_div_w_face(s, 2, call_err)
      uq_v = compute_tdc_Uq_face(s, 2, call_err)
      call emit_ad('tdc_visc_vflag', 'out', 'eq_div_w_1', eq_face)
      call emit_ad('tdc_visc_vflag', 'out', 'uq_face_1', uq_v)
      call emit_real('tdc_visc_vflag', 'out', 'Eq_1', s%Eq(2))
      call emit_real('tdc_visc_vflag', 'out', 'Uq_1', s%Uq(2))
      s%u_flag = .true.; s%v_flag = .false.
      s%u(1:4) = s%v(1:4); s%u_start(1:4) = s%v_start(1:4)
      uq_u = compute_tdc_Uq_dm_cell(s, 2, call_err)
      call emit_ad('tdc_visc_uflag', 'out', 'uq_dm_1', uq_u)
   end subroutine emit_energy_and_tdc_cases

   subroutine emit_eps_grav_cases()
      integer :: call_err
      call reset_base_star(4, .false., .false., .false., .false., .true.)
      s%energy_eqn_option = 'eps_grav'; s%eps_grav_form_for_energy_eqn = .true.
      s%include_composition_in_eps_grav = .true.
      s%lnd(2) = s%lnd(2) + 2.0d-3
      s%lnT(2) = s%lnT(2) + 1.5d-3
      s%dxh_lnd(2) = 2.0d-3; s%dxh_lnT(2) = 1.5d-3
      s%xa(1, 2) = s%xa_start(1, 2) - 5.0d-3
      s%xa(3, 2) = s%xa_start(3, 2) + 5.0d-3
      call set_hydro_vars( &
         s, 1, 4, .true., .false., .true., .false., .false., .false., .false., &
         .true., .true., .true., .true., .true., .true., .false., ierr)

      s%use_time_centered_eps_grav = .false.; s%eos_frac_PC(2) = 0d0
      call emit_star_snapshot('eps_grav_std_uncentered', .false.)
      call eval_eps_grav_and_partials(s, 2, call_err)
      call emit_ad('eps_grav_std_uncentered', 'out', 'eg_1', s%eps_grav_ad(2))
      call emit_real('eps_grav_std_uncentered', 'out', 'deg_dx0_1', s%d_eps_grav_dx(1, 2))
      call emit_real('eps_grav_std_uncentered', 'out', 'deg_dx2_1', s%d_eps_grav_dx(3, 2))

      s%use_time_centered_eps_grav = .true.
      call eval_eps_grav_and_partials(s, 2, call_err)
      call emit_ad('eps_grav_std_tc', 'out', 'eg_1', s%eps_grav_ad(2))

      ! Pure lnS branch via eos_frac_PC > 0 and gam_start >= Gamma_lnS_eps_grav_full_on
      s%eos_frac_PC(2) = 1.0d0
      s%gam_start(2) = s%Gamma_lnS_eps_grav_full_on + 5.0d0
      call eval_eps_grav_and_partials(s, 2, call_err)
      call emit_ad('eps_grav_lns', 'out', 'eg_1', s%eps_grav_ad(2))

      ! Test PC blend (between Gamma_lnS_eps_grav_full_off and full_on) + eps_grav_factor = 0
      s%gam_start(2) = 0.5d0 * (s%Gamma_lnS_eps_grav_full_off + s%Gamma_lnS_eps_grav_full_on)
      call eval_eps_grav_and_partials(s, 2, call_err)
      call emit_ad('eps_grav_pc_blend', 'out', 'eg_1', s%eps_grav_ad(2))

      s%eps_grav_factor = 0d0
      call eval_eps_grav_and_partials(s, 2, call_err)
      call emit_ad('eps_grav_zero_factor', 'out', 'eg_1', s%eps_grav_ad(2))
   end subroutine emit_eps_grav_cases

   subroutine emit_hydro_eqns_cases()
      integer :: nv, call_err
      ! Test eval_equ end-to-end with u_flag = .true. (calls do_uface_and_Pface inside eval_equ!)
      call reset_base_star(4, .true., .false., .false., .false., .false.)
      nv = s%nvar_hydro
      s%u(1:4) = [-1.0d5, -8.0d4, -5.0d4, -2.0d4]
      s%u_start(1:4) = s%u(1:4) * 0.9d0
      s%xh(s%i_u, 1:4) = s%u(1:4)
      s%xh_start(s%i_u, 1:4) = s%u_start(1:4)
      s%dxh_u(1:4) = s%u(1:4) - s%u_start(1:4)
      s%energy_eqn_option = 'dedt'; s%eps_grav_form_for_energy_eqn = .false.
      call set_xscale_info(s, nv, call_err)
      if (call_err /= 0) stop 'set_xscale_info eqns_eval_equ_uflag failed'
      call emit_star_snapshot('eqns_eval_equ_uflag', .false.)
      call eval_equ(s, nv, call_err)
      call emit_int('eqns_eval_equ_uflag', 'out', 'ierr', call_err)
      call emit_real('eqns_eval_equ_uflag', 'out', 'P_surf', s%P_surf)
      call emit_real('eqns_eval_equ_uflag', 'out', 'T_surf', s%T_surf)
      call emit_zone_row('eqns_eval_equ_uflag', 'out', 1, s%i_du_dt, nv)
      call emit_zone_row('eqns_eval_equ_uflag', 'out', 1, s%i_equL, nv)
      call emit_zone_row('eqns_eval_equ_uflag', 'out', 2, s%i_du_dt, nv)
      call emit_zone_row('eqns_eval_equ_uflag', 'out', 2, s%i_dlnE_dt, nv)

      ! Test set_Tsurf_BC max(1d0, lnT1_ad) Heaviside at exact equality lnT(1) = 1.0d0 (#108)
      call reset_base_star(4, .false., .false., .false., .false., .false.)
      nv = s%nvar_hydro
      s%lnT(1) = 1.0d0; s%T(1) = math_exp(1.0d0)
      call set_xscale_info(s, nv, call_err)
      if (call_err /= 0) stop 'set_xscale_info eqns_tsurf_lnt_eq_1 failed'
      call emit_star_snapshot('eqns_tsurf_lnt_eq_1', .false.)
      call eval_equ(s, nv, call_err)
      call emit_int('eqns_tsurf_lnt_eq_1', 'out', 'ierr', call_err)
      call emit_real('eqns_tsurf_lnt_eq_1', 'out', 'P_surf', s%P_surf)
      call emit_real('eqns_tsurf_lnt_eq_1', 'out', 'T_surf', s%T_surf)
      call emit_zone_row('eqns_tsurf_lnt_eq_1', 'out', 1, s%i_equL, nv)

      ! Test set_Psurf_BC max(1d0, lnP1_ad) edge cases (1.0, -0.0, +Inf, -Inf, NaN) via eval_equ
      call reset_base_star(4, .false., .false., .false., .false., .false.)
      nv = s%nvar_hydro
      call set_xscale_info(s, nv, call_err)
      if (call_err /= 0) stop 'set_xscale_info eqns_psurf_lnp_eq_1 failed'
      call emit_star_snapshot('eqns_psurf_lnp_eq_1', .false.)
      s%lnPeos(1) = 1.0d0
      call eval_equ(s, nv, call_err)
      call emit_real('eqns_psurf_lnp_eq_1', 'out', 'P_surf', s%P_surf)
      call emit_real('eqns_psurf_lnp_eq_1', 'out', 'T_surf', s%T_surf)
      call emit_zone_row('eqns_psurf_lnp_eq_1', 'out', 1, s%i_dv_dt, nv)

      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%lnPeos(1) = nan_q()
      call eval_equ(s, nv, call_err)
      call emit_zone_row('eqns_psurf_lnp_nan', 'out', 1, s%i_dv_dt, nv)

      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%lnPeos(1) = neg_zero()
      call eval_equ(s, nv, call_err)
      call emit_zone_row('eqns_psurf_lnp_negzero', 'out', 1, s%i_dv_dt, nv)

      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%lnPeos(1) = pos_inf()
      call eval_equ(s, nv, call_err)
      call emit_zone_row('eqns_psurf_lnp_posinf', 'out', 1, s%i_dv_dt, nv)

      s%equ1 = 0d0; eq_lblk = 0d0; eq_dblk = 0d0; eq_ublk = 0d0
      s%lnPeos(1) = neg_inf()
      call eval_equ(s, nv, call_err)
      call emit_zone_row('eqns_psurf_lnp_neginf', 'out', 1, s%i_dv_dt, nv)
   end subroutine emit_hydro_eqns_cases

end program gen_hydro_eqns_oracles
