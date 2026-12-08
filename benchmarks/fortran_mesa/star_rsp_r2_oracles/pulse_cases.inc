      subroutine emit_pulse_cases(id2)
         use star_def, only: star_ptr
         use star_lib, only: alloc_star
         use alloc, only: set_var_info, allocate_star_info_arrays
         use const_def, only: dp, pi, pi4, msun, rsun, boltz_sigma, standard_cgrav
         use chem_lib, only: basic_composition_info
         use star_utils, only: set_phot_info
         use pulse, only: export_pulse_data, get_pulse_data, write_pulse_data
         integer, intent(in) :: id2

         integer :: id3, ierr, nz, sp, k, i, j, iu
         type (star_info), pointer :: s, s2
         real(dp), allocatable :: gdat(:), pdat(:,:)
         real(dp) :: r_center, m_center, l_center, mstar, xmstar, teff0, lsurf0
         real(dp) :: r_val(6), dm_val(6), m_val(6), t_val(6), rho_val(6), p_val(6)
         real(dp) :: l_val(6), xa_base(10), x_h, x_he, z_m, abar0, zbar0, z53bar0, z2bar0, ye0, mass_corr, sumx

         call star_ptr(id2, s2, ierr)
         if (ierr /= 0) stop 'emit_pulse_cases star_ptr id2 failed'

         call alloc_star(id3, ierr)
         if (ierr /= 0) stop 'emit_pulse_cases alloc_star failed'
         call star_ptr(id3, s, ierr)
         if (ierr /= 0) stop 'emit_pulse_cases star_ptr id3 failed'

         ! Share warm net/eos/kap handles from id2 (leave id3 unfreed at shutdown)
         s% species = s2% species
         s% nvar_chem = s2% nvar_chem
         s% net_handle = s2% net_handle
         s% net_rq => s2% net_rq
         s% chem_id => s2% chem_id
         s% net_iso => s2% net_iso
         s% eos_handle = s2% eos_handle
         s% eos_rq => s2% eos_rq
         s% kap_handle = s2% kap_handle
         s% kap_rq => s2% kap_rq

         nz = 6
         s% nz = nz
         s% rotation_flag = .false.
         s% v_flag = .true.
         s% RSP_flag = .false.
         s% RSP2_flag = .false.
         s% fill_arrays_with_NaNs = .false.
         s% zero_when_allocate = .true.
         call set_var_info(s, ierr)
         if (ierr /= 0) stop 'emit_pulse_cases set_var_info failed'
         call allocate_star_info_arrays(s, ierr)
         if (ierr /= 0) stop 'emit_pulse_cases allocate_star_info_arrays failed'

         sp = s% species
         if (sp /= 10) stop 'emit_pulse_cases unexpected species count'

         xa_base = (/ 0.73d0, 1.0d-5, 2.0d-5, 0.26297d0, 1.4d-3, 5.0d-4, 4.0d-3, 2.0d-4, 8.0d-4, 1.0d-4 /)
         m_center = 3.0d0 * msun
         r_center = 1.8d11
         l_center = 1.4d36
         dm_val = (/ 1.0d29, 2.0d29, 4.0d29, 8.0d29, 1.6d30, 3.2d30 /)
         xmstar = sum(dm_val)
         mstar = m_center + xmstar
         m_val(nz) = m_center + dm_val(nz)
         do k = nz - 1, 1, -1
            m_val(k) = m_val(k + 1) + dm_val(k)
         end do
         r_val = (/ 5.0d11, 4.6d11, 4.1d11, 3.5d11, 2.9d11, 2.3d11 /)
         t_val = (/ 6.0d3, 1.2d4, 2.4d4, 4.5d4, 8.0d4, 1.3d5 /)
         rho_val = (/ 1.0d-9, 5.0d-9, 2.0d-8, 8.0d-8, 3.0d-7, 1.0d-6 /)
         p_val = (/ 6.0d2, 6.0d3, 4.8d4, 3.6d5, 2.4d6, 1.3d7 /)
         teff0 = 6.0d3
         lsurf0 = pi4 * r_val(1)**2 * boltz_sigma * teff0**4
         l_val = (/ lsurf0, lsurf0*0.99d0, lsurf0*0.98d0, lsurf0*0.96d0, lsurf0*0.94d0, lsurf0*0.92d0 /)

         s% mstar = mstar
         s% xmstar = xmstar
         s% M_center = m_center
         s% r_center = r_center
         s% L_center = l_center
         s% v_center = 0d0
         s% star_age = 1.25d7
         s% initial_y = 0.263d0
         s% initial_z = 0.007d0
         s% mixing_length_alpha = 1.8d0
         s% calculate_Brunt_N2 = .true.
         s% interpolate_rho_for_pulse_data = .false.
         s% add_double_points_to_pulse_data = .false.
         s% max_number_of_double_points = 0
         s% threshold_grad_mu_for_double_point = 0.1d0
         s% fgong_ivers = 300
         s% fgong_header(:) = 'spyres_pulse_oracle'
         s% fgong_zero_A_inside_r = 0d0
         s% format_for_osc_data = '(1P5E16.9,X)'
         s% largest_conv_mixing_region = 0
         s% mixing_region_bottom(:) = 0
         s% mixing_type(:) = 0
         s% tau_factor = 1.0d0
         s% tau_base = 2d0 / 3d0
         s% pextra_factor = 1.0d0
         s% atm_option = 'T_tau'
         s% atm_T_tau_relation = 'Eddington'
         s% atm_T_tau_opacity = 'fixed'
         s% atm_T_tau_errtol = 1d-8
         s% atm_T_tau_max_iters = 100
         s% atm_T_tau_max_steps = 1000
         s% atm_build_tau_outer = 1d-3
         s% atm_build_dlogtau = 0.01
         s% atm_build_errtol = 1d-8
         s% use_other_kap = .false.
         s% use_simple_es_for_kap = .false.
         s% use_other_get_pulse_data = .false.
         s% use_other_edit_pulse_data = .false.
         s% use_other_export_pulse_data = .false.

         do k = 1, nz
            s% xa(:, k) = xa_base
            if (k >= 4) then
               s% xa(1, k) = 0.70d0
               s% xa(4, k) = 0.29297d0
            end if
            call basic_composition_info( &
               sp, s% chem_id, s% xa(:, k), x_h, x_he, z_m, &
               abar0, zbar0, z2bar0, z53bar0, ye0, mass_corr, sumx)
            s% X(k) = x_h
            s% Y(k) = x_he
            s% Z(k) = z_m
            s% abar(k) = abar0
            s% zbar(k) = zbar0
            s% z53bar(k) = z53bar0
            s% ye(k) = ye0
            s% mu(k) = 1d0 / (2d0*x_h + 0.75d0*x_he + 0.5d0*z_m)
            s% dxdt_nuc(:, k) = 0d0
            s% r(k) = r_val(k)
            if (k < nz) then
               s% rmid(k) = (0.5d0 * (r_val(k)**3 + r_val(k+1)**3))**(1d0/3d0)
            else
               s% rmid(k) = (0.5d0 * (r_val(k)**3 + r_center**3))**(1d0/3d0)
            end if
            s% dm(k) = dm_val(k)
            s% dq(k) = dm_val(k) / xmstar
            s% m(k) = m_val(k)
            s% m_grav(k) = m_val(k)
            s% cgrav(k) = standard_cgrav
            s% grav(k) = standard_cgrav * m_val(k) / (r_val(k)**2)
            s% L(k) = l_val(k)
            s% T(k) = t_val(k)
            s% rho(k) = rho_val(k)
            s% Peos(k) = p_val(k)
            s% Pgas(k) = 0.9d0 * p_val(k)
            s% lnPeos(k) = log(p_val(k))
            s% lnd(k) = log(rho_val(k))
            s% lnT(k) = log(t_val(k))
            s% lnR(k) = log(r_val(k))
            s% xh(s% i_lnd, k) = s% lnd(k)
            s% xh(s% i_lnT, k) = s% lnT(k)
            s% xh(s% i_lnR, k) = s% lnR(k)
            s% xh(s% i_lum, k) = s% L(k)
            s% xh(s% i_v, k) = 1.0d4 * dble(k)
            s% v(k) = s% xh(s% i_v, k)
            s% omega(k) = 0d0
            s% gamma1(k) = 5d0 / 3d0
            s% grada(k) = 0.4d0
            s% gradT(k) = 0.25d0 + 0.02d0 * dble(k)
            s% gradr(k) = 0.30d0 + 0.02d0 * dble(k)
            s% chiT(k) = 1.05d0
            s% chiRho(k) = 1.02d0
            s% cp(k) = 2.0d8
            s% Cv(k) = 1.2d8
            s% csound(k) = sqrt(s% gamma1(k) * s% Peos(k) / s% rho(k))
            s% scale_height(k) = s% Peos(k) / (s% grav(k) * s% rho(k))
            s% brunt_N2(k) = 1.0d-8 * dble(k)
            s% opacity(k) = 0.4d0 + 0.1d0 * dble(k)
            s% d_opacity_dlnT(k) = -0.2d0
            s% d_opacity_dlnd(k) = 0.15d0
            s% eps_nuc(k) = 1.0d-5 * dble(k)
            s% d_epsnuc_dlnT(k) = 4.0d-5 * dble(k)
            s% d_epsnuc_dlnd(k) = 1.0d-5 * dble(k)
            s% eps_grav_ad(k)% val = -0.5d0 * dble(k)
            s% eps_grav_ad(k)% d1Array(:) = 0d0
            s% lnS(k) = 20.0d0 - 0.1d0 * dble(k)
            s% lnfree_e(k) = -1.0d0 + 0.05d0 * dble(k)
            s% tau(k) = 0.6d0 + 10.0d0 * dble(k - 1)
         end do

         call set_phot_info(s)

         ! Emit inputs cleanly for Rust reconstruction
         call emit_int('pulse_state', 'in', 'nz', nz)
         call emit_real('pulse_state', 'in', 'mstar', s% mstar)
         call emit_real('pulse_state', 'in', 'xmstar', s% xmstar)
         call emit_real('pulse_state', 'in', 'M_center', s% M_center)
         call emit_real('pulse_state', 'in', 'r_center', s% r_center)
         call emit_real('pulse_state', 'in', 'L_center', s% L_center)
         call emit_real('pulse_state', 'in', 'star_age', s% star_age)
         call emit_real('pulse_state', 'in', 'initial_y', s% initial_y)
         call emit_real('pulse_state', 'in', 'initial_z', s% initial_z)
         call emit_real('pulse_state', 'in', 'Teff', s% Teff)
         call emit_real('pulse_state', 'in', 'photosphere_r', s% photosphere_r)
         call emit_real('pulse_state', 'in', 'tau_factor', s% tau_factor)
         call emit_real('pulse_state', 'in', 'tau_base', s% tau_base)
         call emit_real('pulse_state', 'in', 'atm_build_dlogtau', s% atm_build_dlogtau)
         call emit_real('pulse_state', 'in', 'mixing_length_alpha', s% mixing_length_alpha)

         do k = 1, nz
            call emit_real('pulse_state', 'in', p_fk('r', k), s% r(k))
            call emit_real('pulse_state', 'in', p_fk('m', k), s% m(k))
            call emit_real('pulse_state', 'in', p_fk('dm', k), s% dm(k))
            call emit_real('pulse_state', 'in', p_fk('dq', k), s% dq(k))
            call emit_real('pulse_state', 'in', p_fk('rmid', k), s% rmid(k))
            call emit_real('pulse_state', 'in', p_fk('L', k), s% L(k))
            call emit_real('pulse_state', 'in', p_fk('Peos', k), s% Peos(k))
            call emit_real('pulse_state', 'in', p_fk('Pgas', k), s% Pgas(k))
            call emit_real('pulse_state', 'in', p_fk('rho', k), s% rho(k))
            call emit_real('pulse_state', 'in', p_fk('T', k), s% T(k))
            call emit_real('pulse_state', 'in', p_fk('mu', k), s% mu(k))
            call emit_real('pulse_state', 'in', p_fk('abar', k), s% abar(k))
            call emit_real('pulse_state', 'in', p_fk('zbar', k), s% zbar(k))
            call emit_real('pulse_state', 'in', p_fk('ye', k), s% ye(k))
            call emit_real('pulse_state', 'in', p_fk('brunt_N2', k), s% brunt_N2(k))
            call emit_real('pulse_state', 'in', p_fk('grav', k), s% grav(k))
            call emit_real('pulse_state', 'in', p_fk('cgrav', k), s% cgrav(k))
            call emit_real('pulse_state', 'in', p_fk('gamma1', k), s% gamma1(k))
            call emit_real('pulse_state', 'in', p_fk('grada', k), s% grada(k))
            call emit_real('pulse_state', 'in', p_fk('gradT', k), s% gradT(k))
            call emit_real('pulse_state', 'in', p_fk('gradr', k), s% gradr(k))
            call emit_real('pulse_state', 'in', p_fk('chiT', k), s% chiT(k))
            call emit_real('pulse_state', 'in', p_fk('chiRho', k), s% chiRho(k))
            call emit_real('pulse_state', 'in', p_fk('cp', k), s% cp(k))
            call emit_real('pulse_state', 'in', p_fk('Cv', k), s% Cv(k))
            call emit_real('pulse_state', 'in', p_fk('csound', k), s% csound(k))
            call emit_real('pulse_state', 'in', p_fk('scale_height', k), s% scale_height(k))
            call emit_real('pulse_state', 'in', p_fk('opacity', k), s% opacity(k))
            call emit_real('pulse_state', 'in', p_fk('d_opacity_dlnT', k), s% d_opacity_dlnT(k))
            call emit_real('pulse_state', 'in', p_fk('d_opacity_dlnd', k), s% d_opacity_dlnd(k))
            call emit_real('pulse_state', 'in', p_fk('eps_nuc', k), s% eps_nuc(k))
            call emit_real('pulse_state', 'in', p_fk('d_epsnuc_dlnT', k), s% d_epsnuc_dlnT(k))
            call emit_real('pulse_state', 'in', p_fk('d_epsnuc_dlnd', k), s% d_epsnuc_dlnd(k))
            call emit_real('pulse_state', 'in', p_fk('eps_grav', k), s% eps_grav_ad(k)% val)
            call emit_real('pulse_state', 'in', p_fk('v', k), s% v(k))
            call emit_real('pulse_state', 'in', p_fk('lnS', k), s% lnS(k))
            call emit_real('pulse_state', 'in', p_fk('lnfree_e', k), s% lnfree_e(k))
            call emit_real('pulse_state', 'in', p_fk('tau', k), s% tau(k))
            call emit_real('pulse_state', 'in', p_fk('X', k), s% X(k))
            call emit_real('pulse_state', 'in', p_fk('Y', k), s% Y(k))
            call emit_real('pulse_state', 'in', p_fk('Z', k), s% Z(k))
            do i = 1, sp
               call emit_real('pulse_state', 'in', p_fij('xa', i, k), s% xa(i, k))
            end do
         end do

         ! 1. GYRE schema=101 no-atm (+ export_pulse_data)
         s% gyre_data_schema = 101
         call export_pulse_data(id3, 'gyre', 'build_pulse_tmp.dat', .true., .false., .false., ierr)
         if (ierr /= 0) stop 'export gyre 101 failed'
         open(newunit=iu, file='build_pulse_tmp.dat', status='old'); close(iu, status='delete')
         call get_pulse_data(id3, 'gyre', .true., .false., .false., gdat, pdat, ierr)
         if (ierr /= 0) stop 'get gyre 101 failed'
         call emit_pulse_arrays('pulse_gyre_101_noatm', gdat, pdat)

         ! 2. GYRE schema=101 with atm
         s% gyre_data_schema = 101
         call get_pulse_data(id3, 'gyre', .true., .false., .true., gdat, pdat, ierr)
         if (ierr /= 0) stop 'get gyre 101 atm failed'
         call emit_pulse_arrays('pulse_gyre_101_atm', gdat, pdat)

         ! 3. GSM schema=110 keep_surf no-center no-atm (+ export_pulse_data HDF5)
         s% gyre_data_schema = 110
         call export_pulse_data(id3, 'gsm', 'build_pulse_tmp.gsm', .false., .true., .false., ierr)
         if (ierr /= 0) stop 'export gsm 110 failed'
         open(newunit=iu, file='build_pulse_tmp.gsm', status='old'); close(iu, status='delete')
         call get_pulse_data(id3, 'gsm', .false., .true., .false., gdat, pdat, ierr)
         if (ierr /= 0) stop 'get gsm 110 failed'
         call emit_pulse_arrays('pulse_gsm_110_noatm', gdat, pdat)

         ! 4. FGONG no-atm and atm (+ write_pulse_data + double points)
         call get_pulse_data(id3, 'fgong', .true., .false., .false., gdat, pdat, ierr)
         if (ierr /= 0) stop 'get fgong noatm failed'
         call write_pulse_data(id3, 'fgong', 'build_pulse_tmp.dat', gdat, pdat, ierr)
         if (ierr /= 0) stop 'write fgong failed'
         open(newunit=iu, file='build_pulse_tmp.dat', status='old'); close(iu, status='delete')
         call emit_pulse_arrays('pulse_fgong_noatm', gdat, pdat)

         call get_pulse_data(id3, 'fgong', .true., .false., .true., gdat, pdat, ierr)
         if (ierr /= 0) stop 'get fgong atm failed'
         call emit_pulse_arrays('pulse_fgong_atm', gdat, pdat)

         s% add_double_points_to_pulse_data = .true.
         s% max_number_of_double_points = 5
         s% threshold_grad_mu_for_double_point = 0.01d0
         call get_pulse_data(id3, 'fgong', .true., .false., .false., gdat, pdat, ierr)
         if (ierr /= 0) stop 'get fgong dbl failed'
         call emit_pulse_arrays('pulse_fgong_dbl', gdat, pdat)
         s% add_double_points_to_pulse_data = .false.
         s% max_number_of_double_points = 0

         ! 5. OSC no-atm and atm (+ write_pulse_data)
         call get_pulse_data(id3, 'osc', .true., .false., .false., gdat, pdat, ierr)
         if (ierr /= 0) stop 'get osc noatm failed'
         call write_pulse_data(id3, 'osc', 'build_pulse_tmp.dat', gdat, pdat, ierr)
         if (ierr /= 0) stop 'write osc failed'
         open(newunit=iu, file='build_pulse_tmp.dat', status='old'); close(iu, status='delete')
         call emit_pulse_arrays('pulse_osc_noatm', gdat, pdat)

         call get_pulse_data(id3, 'osc', .true., .false., .true., gdat, pdat, ierr)
         if (ierr /= 0) stop 'get osc atm failed'
         call emit_pulse_arrays('pulse_osc_atm', gdat, pdat)

         ! 6. CAFEIN no-atm and atm (+ write_pulse_data)
         call get_pulse_data(id3, 'cafein', .true., .false., .false., gdat, pdat, ierr)
         if (ierr /= 0) stop 'get cafein noatm failed'
         call write_pulse_data(id3, 'cafein', 'build_pulse_tmp.dat', gdat, pdat, ierr)
         if (ierr /= 0) stop 'write cafein failed'
         open(newunit=iu, file='build_pulse_tmp.dat', status='old'); close(iu, status='delete')
         call emit_pulse_arrays('pulse_cafein_noatm', gdat, pdat)

         call get_pulse_data(id3, 'cafein', .true., .false., .true., gdat, pdat, ierr)
         if (ierr /= 0) stop 'get cafein atm failed'
         call emit_pulse_arrays('pulse_cafein_atm', gdat, pdat)

         ! 7. SAIO and GR1D with nz = 1 (avoids #169 uninitialized-kap / j=j+1 bugs)
         s% nz = 1
         call get_pulse_data(id3, 'saio', .false., .false., .false., gdat, pdat, ierr)
         if (ierr /= 0) stop 'get saio nz1 noatm failed'
         call write_pulse_data(id3, 'saio', 'build_pulse_tmp.dat', gdat, pdat, ierr)
         if (ierr /= 0) stop 'write saio failed'
         open(newunit=iu, file='build_pulse_tmp.dat', status='old'); close(iu, status='delete')
         call emit_pulse_arrays('pulse_saio_nz1_noatm', gdat, pdat)

         call get_pulse_data(id3, 'saio', .false., .false., .true., gdat, pdat, ierr)
         if (ierr /= 0) stop 'get saio nz1 atm failed'
         call emit_pulse_arrays('pulse_saio_nz1_atm', gdat, pdat)

         call get_pulse_data(id3, 'gr1d', .false., .false., .false., gdat, pdat, ierr)
         if (ierr /= 0) stop 'get gr1d nz=1 failed'
         call emit_pulse_arrays('pulse_gr1d_nz1', gdat, pdat)
      end subroutine emit_pulse_cases

      character(len=32) function p_fk(name, k_idx)
         character(len=*), intent(in) :: name
         integer, intent(in) :: k_idx
         write(p_fk, '(A,"(",I0,")")') trim(name), k_idx
      end function p_fk

      character(len=32) function p_fij(name, i_idx, j_idx)
         character(len=*), intent(in) :: name
         integer, intent(in) :: i_idx, j_idx
         write(p_fij, '(A,"(",I0,",",I0,")")') trim(name), i_idx, j_idx
      end function p_fij

      subroutine emit_pulse_arrays(cid, g, p)
         character(len=*), intent(in) :: cid
         real(dp), intent(in) :: g(:), p(:,:)
         integer :: ng, nr, nc, ii, jj
         ng = size(g)
         nr = size(p, 1)
         nc = size(p, 2)
         call emit_int(cid, 'out', 'ng', ng)
         call emit_int(cid, 'out', 'nr', nr)
         call emit_int(cid, 'out', 'nc', nc)
         do ii = 1, ng
            call emit_real(cid, 'out', p_fk('g', ii), g(ii))
         end do
         do jj = 1, nc
            do ii = 1, nr
               call emit_real(cid, 'out', p_fij('p', ii, jj), p(ii, jj))
            end do
         end do
      end subroutine emit_pulse_arrays
