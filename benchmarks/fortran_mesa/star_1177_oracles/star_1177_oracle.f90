! SPDX-License-Identifier: GPL-3.0-or-later
!
! Issue #1177 parity oracle driver against compiled MESA 26.4.1 (libstar.a):
!   1. mesh_plan::do_mesh_plan (split1 non-merger, from-merger, max_allowed_nz)
!   2. rsp_step::calc_Hp_face (dHp_dVol_{00,out} associativity across f_Edd)
!   3. rsp_step::calc_Lc (dLc_dVol_{00,out} and all 12 outputs across IBOTOM/NZN)

program star_1177_oracle
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use const_def, only: dp, pi, standard_cgrav, no_mixing
   use math_lib, only: math_init, MATH_BACKEND
   use star_def, only: star_info, star_ptr
   use star_lib, only: alloc_star, free_star
   use star_job_ctrls_io, only: set_default_star_job_controls, store_star_job_controls
   use ctrls_io, only: set_default_controls, store_controls
   use mesh_functions, only: max_allowed_gvals
   use mesh_plan, only: do_mesh_plan
   use rsp_def
   use rsp_step, only: calc_Prad, calc_Hp_face, calc_Y_face, calc_PII_face, calc_Lc
   implicit none

   integer :: nargs, ierr, iout, star_id
   type(star_info), pointer :: s
   character(len=512) :: outfile, version_file, mesa_version, sdk_version, compiler

   nargs = command_argument_count()
   if (nargs /= 2) stop 'usage: star_1177_oracle <outfile> <mesa_version_file>'
   call get_command_argument(1, outfile)
   call get_command_argument(2, version_file)

   open(unit=21, file=trim(version_file), status='old', action='read', iostat=ierr)
   if (ierr /= 0) stop 'cannot open version file'
   read(21, '(A)') mesa_version
   close(21)
   call get_environment_variable('MESASDK_VERSION', sdk_version)
   if (len_trim(sdk_version) == 0) sdk_version = 'unknown'
   compiler = f90_compiler_version()

   call math_init()

   ierr = 0
   call alloc_star(star_id, ierr)
   if (ierr /= 0) stop 'alloc_star failed'
   call star_ptr(star_id, s, ierr)
   if (ierr /= 0) stop 'star_ptr failed'
   call set_default_star_job_controls()
   call store_star_job_controls(s, ierr)
   if (ierr /= 0) stop 'store_star_job_controls failed'
   call set_default_controls()
   call store_controls(s, ierr)
   if (ierr /= 0) stop 'store_controls failed'

   s% log_directory = '.'

   iout = 20
   open(unit=iout, file=trim(outfile), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'cannot open output file'

   write(iout, '(A)') '# star #1177 parity oracle: mesh_plan::do_mesh_plan (split1), rsp_step::calc_Hp_face, rsp_step::calc_Lc'
   write(iout, '(A)') '# MESA version: '//trim(adjustl(mesa_version))
   write(iout, '(A)') '# MESA commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(iout, '(A)') '# compiler: '//trim(compiler)
   write(iout, '(A)') '# MESA SDK: '//trim(adjustl(sdk_version))
   write(iout, '(A)') '# math backend: '//trim(adjustl(MATH_BACKEND))

   call emit_mesh_plan_cases(s, iout)
   call emit_hp_face_cases(s, iout)
   call emit_calc_lc_cases(s, iout)

   close(iout)
   call free_star(star_id, ierr)

contains

   pure function to_hex(x) result(h)
      real(dp), intent(in) :: x
      character(len=16) :: h
      write(h, '(Z16.16)') transfer(x, 0_int64)
   end function to_hex

   pure real(dp) function from_hex(bits)
      integer(int64), intent(in) :: bits
      from_hex = transfer(bits, 0.0_dp)
   end function from_hex

   subroutine setup_mesh_star(s, nz_old)
      type(star_info), pointer :: s
      integer, intent(in) :: nz_old
      integer :: k

      if (associated(s% r)) deallocate(s% r)
      if (associated(s% lnR)) deallocate(s% lnR)
      if (associated(s% csound)) deallocate(s% csound)
      if (associated(s% gradr)) deallocate(s% gradr)
      if (associated(s% grada)) deallocate(s% grada)
      if (associated(s% m)) deallocate(s% m)
      if (associated(s% v)) deallocate(s% v)
      if (associated(s% mixing_type)) deallocate(s% mixing_type)
      if (associated(s% xa)) deallocate(s% xa)

      s% nz = nz_old
      s% species = 2
      allocate(s% r(nz_old), s% lnR(nz_old), s% csound(nz_old), &
         s% gradr(nz_old), s% grada(nz_old), s% m(nz_old), &
         s% v(nz_old), s% mixing_type(nz_old), s% xa(2, nz_old))

      s% set_min_D_mix = .false.
      s% min_D_mix = 0.0_dp
      s% R_center = 1.0e8_dp
      s% mesh_min_dr_div_cs = 0.0_dp
      s% mesh_min_dr_div_dRstar = 0.0_dp
      s% mesh_min_dlnR = 0.0_dp
      s% min_dq_for_xa = 0.45_dp
      s% min_dq_for_xa_convective = 0.0_dp
      s% min_dq_for_logT = 0.0_dp
      s% use_hydro_merge_limits_in_mesh_plan = .false.
      s% merge_amr_du_div_cs_limit_only_for_compression = .false.
      s% merge_amr_max_abs_du_div_cs = 1.0_dp
      s% merge_amr_inhibit_at_jumps = .false.
      s% v_flag = .false.
      s% max_delta_x_for_merge = 1.0_dp
      s% do_phase_separation = .false.
      s% crystal_core_boundary_mass = 0.0_dp
      s% merge_if_dlnR_too_small = .false.
      s% merge_if_dr_div_cs_too_small = .false.
      s% merge_if_dr_div_dRstar_too_small = .false.
      s% stop_for_bad_nums = .false.

      do k = 1, nz_old
         s% r(k) = 1.0e11_dp * real(nz_old + 1 - k, dp) / real(nz_old, dp)
         s% lnR(k) = log(s% r(k))
         s% csound(k) = 1.0e7_dp
         s% gradr(k) = 0.1_dp
         s% grada(k) = 0.4_dp
         s% m(k) = 2.0e33_dp * real(nz_old + 1 - k, dp) / real(nz_old, dp)
         s% v(k) = 0.0_dp
         s% mixing_type(k) = no_mixing
         s% xa(1, k) = 0.7_dp
         s% xa(2, k) = 0.3_dp
      end do
   end subroutine setup_mesh_star

   subroutine run_one_mesh_case(s, u, case_name, nz_old, max_allowed_nz, okay_to_merge, &
         dq_init, gval_init, mesh_ratio, max_surf_dq, max_cntr_dq, min_dq_xa)
      type(star_info), pointer :: s
      integer, intent(in) :: u, nz_old, max_allowed_nz
      character(len=*), intent(in) :: case_name
      logical, intent(in) :: okay_to_merge
      real(dp), intent(in) :: dq_init(nz_old), gval_init(nz_old)
      real(dp), intent(in) :: mesh_ratio, max_surf_dq, max_cntr_dq, min_dq_xa

      real(dp), pointer :: D_mix(:), xq_old(:), dq_old(:), gvals(:,:), delta_gval_max(:)
      logical, pointer :: do_not_split(:)
      real(dp), pointer :: xq_new(:), dq_new(:)
      integer, pointer :: which_gval(:), comes_from(:)
      character(len=32) :: gval_names(max_allowed_gvals)
      logical :: gval_is_xa_function(max_allowed_gvals), gval_is_logT_function(max_allowed_gvals)
      real(dp) :: min_dq, max_dq, min_dq_for_split, min_surf_dq
      integer :: nz_new, ierr, k, merge_flag

      call setup_mesh_star(s, nz_old)
      s% min_dq_for_xa = min_dq_xa

      allocate(D_mix(nz_old), xq_old(nz_old), dq_old(nz_old), &
         do_not_split(nz_old), gvals(nz_old, 1), delta_gval_max(nz_old))
      allocate(xq_new(nz_old + 16), dq_new(nz_old + 16), &
         which_gval(nz_old + 16), comes_from(nz_old + 16))

      D_mix = 0.0_dp
      dq_old = dq_init
      xq_old(1) = 0.0_dp
      do k = 2, nz_old
         xq_old(k) = xq_old(k - 1) + dq_old(k - 1)
      end do
      do_not_split = .false.
      gvals(:, 1) = gval_init
      delta_gval_max = 0.5_dp
      gval_names = ''
      gval_names(1) = 'xa_h1'
      gval_is_xa_function = .false.
      gval_is_xa_function(1) = .true.
      gval_is_logT_function = .false.

      min_dq = 1.0e-2_dp
      max_dq = 0.9_dp
      min_dq_for_split = 1.0e-2_dp
      min_surf_dq = 0.0_dp
      nz_new = -999
      ierr = 0

      call do_mesh_plan( &
         s, nz_old, max_allowed_nz, okay_to_merge, D_mix, &
         -1, 1, xq_old, dq_old, &
         min_dq, max_dq, min_dq_for_split, mesh_ratio, &
         do_not_split, 1, gval_names, &
         gval_is_xa_function, gval_is_logT_function, gvals, &
         delta_gval_max, max_cntr_dq, max_surf_dq, min_surf_dq, &
         10, 10, 10, &
         nz_new, xq_new, dq_new, which_gval, comes_from, ierr)

      merge_flag = 0
      if (okay_to_merge) merge_flag = 1
      write(u, '(A,1X,A,1X,I0,1X,I0,1X,I0,1X,I0,1X,I0,7(1X,A16))') &
         'MESH_PLAN_HDR', trim(case_name), nz_old, max_allowed_nz, merge_flag, ierr, nz_new, &
         to_hex(min_dq), to_hex(max_dq), to_hex(min_dq_for_split), &
         to_hex(mesh_ratio), to_hex(max_cntr_dq), to_hex(max_surf_dq), to_hex(min_dq_xa)

      do k = 1, nz_old
         write(u, '(A,1X,A,1X,I0,3(1X,A16))') &
            'MESH_OLD', trim(case_name), k, to_hex(xq_old(k)), to_hex(dq_old(k)), to_hex(gvals(k, 1))
      end do

      if (ierr == 0) then
         do k = 1, nz_new
            write(u, '(A,1X,A,1X,I0,2(1X,A16),2(1X,I0))') &
               'MESH_NEW', trim(case_name), k, to_hex(xq_new(k)), to_hex(dq_new(k)), &
               which_gval(k), comes_from(k)
         end do
      end if

      deallocate(D_mix, xq_old, dq_old, do_not_split, gvals, delta_gval_max)
      deallocate(xq_new, dq_new, which_gval, comes_from)
   end subroutine run_one_mesh_case

   subroutine emit_mesh_plan_cases(s, u)
      type(star_info), pointer :: s
      integer, intent(in) :: u

      real(dp) :: dq6_a(6), g6(6), dq6_b(6)

      ! Case 1: max_allowed_nz = 4; pick_new_points builds nz_new = 4 (0.10, 0.35, 0.25, 0.30),
      ! then smooth_new_points calls split1(2, ierr) which increments nz_new to 5 > 4
      ! before returning ierr = -1.
      dq6_a = [0.10_dp, 0.35_dp, 0.25_dp, 0.15_dp, 0.10_dp, 0.05_dp]
      g6 = [1.0_dp, 1.0_dp, 1.0_dp, 1.0_dp, 1.0_dp, 1.0_dp]

      call run_one_mesh_case(s, u, 'mesh_split1_max_nz_err', 6, 4, .false., &
         dq6_a, g6, 2.0_dp, 0.10_dp, 0.35_dp, 0.35_dp)

      ! Case 2: same mesh with max_allowed_nz = 64; split1 succeeds (from_merger=.false.).
      call run_one_mesh_case(s, u, 'mesh_split1_non_merger', 6, 64, .false., &
         dq6_a, g6, 2.0_dp, 0.10_dp, 0.35_dp, 0.35_dp)

      ! Case 3: okay_to_merge=.true. merges cells 2..4 (3*0.15=0.45), then split1
      ! breaks up the merger along old cell boundaries (from_merger=.true.).
      dq6_b = [0.15_dp, 0.15_dp, 0.15_dp, 0.15_dp, 0.20_dp, 0.20_dp]
      call run_one_mesh_case(s, u, 'mesh_split1_from_merger', 6, 64, .true., &
         dq6_b, g6, 2.0_dp, 0.15_dp, 0.45_dp, 0.45_dp)
   end subroutine emit_mesh_plan_cases

   subroutine alloc_rsp_star_arrays(s, nzn_val)
      type(star_info), pointer :: s
      integer, intent(in) :: nzn_val

      if (associated(s% r)) deallocate(s% r)
      if (associated(s% lnR)) deallocate(s% lnR)
      if (associated(s% m)) deallocate(s% m)
      if (associated(s% cgrav)) deallocate(s% cgrav)
      if (associated(s% Vol)) deallocate(s% Vol)
      if (associated(s% T)) deallocate(s% T)
      if (associated(s% lnT)) deallocate(s% lnT)
      if (associated(s% Pgas)) deallocate(s% Pgas)
      if (associated(s% Prad)) deallocate(s% Prad)
      if (associated(s% erad)) deallocate(s% erad)
      if (associated(s% f_Edd)) deallocate(s% f_Edd)
      if (associated(s% Hp_face)) deallocate(s% Hp_face)
      if (associated(s% Y_face)) deallocate(s% Y_face)
      if (associated(s% PII)) deallocate(s% PII)
      if (associated(s% Lc)) deallocate(s% Lc)
      if (associated(s% RSP_w)) deallocate(s% RSP_w)
      if (associated(s% Cp)) deallocate(s% Cp)
      if (associated(s% QQ)) deallocate(s% QQ)
      if (associated(s% dm)) deallocate(s% dm)
      if (associated(s% dm_bar)) deallocate(s% dm_bar)
      if (associated(s% csound)) deallocate(s% csound)
      if (associated(s% gradr)) deallocate(s% gradr)
      if (associated(s% grada)) deallocate(s% grada)
      if (associated(s% v)) deallocate(s% v)
      if (associated(s% mixing_type)) deallocate(s% mixing_type)
      if (associated(s% xa)) deallocate(s% xa)

      s% nz = nzn_val
      s% species = 2
      allocate(s% r(nzn_val), s% lnR(nzn_val), s% m(nzn_val), s% cgrav(nzn_val), &
         s% Vol(nzn_val), s% T(nzn_val), s% lnT(nzn_val), s% Pgas(nzn_val), &
         s% Prad(nzn_val), s% erad(nzn_val), s% f_Edd(nzn_val), &
         s% Hp_face(nzn_val), s% Y_face(nzn_val), s% PII(nzn_val), s% Lc(nzn_val), &
         s% RSP_w(nzn_val), s% Cp(nzn_val), s% QQ(nzn_val), s% dm(nzn_val), &
         s% dm_bar(nzn_val))
   end subroutine alloc_rsp_star_arrays

   subroutine setup_rsp_env(s, nzn_val, alfa_val, alfac_val, alfas_val, efl0_val, nz_div_ibot, iso_fedd)
      type(star_info), pointer :: s
      integer, intent(in) :: nzn_val
      real(dp), intent(in) :: alfa_val, alfac_val, alfas_val, efl0_val, nz_div_ibot
      logical, intent(in) :: iso_fedd
      integer :: i, k
      real(dp) :: fk, v_k, t_k

      call alloc_rsp_star_arrays(s, nzn_val)
      s% RSP_alfa = alfa_val
      s% RSP_alfap = 0.2_dp
      s% RSP_alfam = 0.25_dp
      s% RSP_alfat = 0.05_dp
      s% RSP_alfas = alfas_val
      s% RSP_alfac = alfac_val
      s% RSP_alfad = 1.0_dp
      s% RSP_gammar = 0.0_dp
      s% RSP_efl0 = efl0_val
      s% RSP_nz_div_IBOTOM = nz_div_ibot
      s% RSP_cq = 4.0_dp
      s% RSP_zsh = 0.1_dp

      call init_def(s)
      call init_allocate(s, nzn_val)

      s% r_center = 1.0e10_dp
      do k = 1, nzn_val
         fk = real(k, dp)
         s% r(k) = 5.0e11_dp - 4.0e10_dp * (fk - 1.0_dp) + 1.2345678901234e7_dp * fk
         s% lnR(k) = log(s% r(k))
         s% m(k) = 2.0e33_dp - 1.0e30_dp * (fk - 1.0_dp)
         s% cgrav(k) = standard_cgrav
         s% dm(k) = 2.0e29_dp
         s% dm_bar(k) = 2.0e29_dp
         v_k = 1.37e5_dp * (1.0_dp + 0.37_dp * fk)
         s% Vol(k) = v_k
         t_k = 6.5e3_dp * (1.0_dp + 1.13_dp * fk)
         s% T(k) = t_k
         s% lnT(k) = log(t_k)
         ! Set Pgas comparable to/smaller than Prad on outer zones so Vol*d_Pr_dVol + Pgas + Prad
         ! exhibits exact cancellation sensitivity.
         if (iso_fedd) then
            s% f_Edd(k) = f_Edd_isotropic
            s% Pgas(k) = 1.0e2_dp * (0.17_dp + 0.31_dp * fk)
            s% erad(k) = 3.0_dp * (1.0e6_dp * (1.0_dp + 0.43_dp * fk)) * v_k
         else
            s% f_Edd(k) = 0.35_dp + 0.1_dp * fk
            s% Pgas(k) = 1.0e3_dp * (0.73_dp + 0.29_dp * fk)
            s% erad(k) = 2.5e6_dp * (1.0_dp + 0.51_dp * fk) * v_k
         end if
         s% Cp(k) = 2.1e8_dp * (1.0_dp + 0.07_dp * fk)
         s% QQ(k) = 1.0_dp / t_k * (1.0_dp + 0.03_dp * fk)
         s% RSP_w(k) = 2.5e5_dp * (1.0_dp + 0.19_dp * fk)
         s% Hp_face(k) = 0.0_dp
         s% Y_face(k) = 0.0_dp
         s% PII(k) = 0.0_dp
         s% Lc(k) = -99.0_dp
      end do

      do i = 1, nzn_val
         k = nzn_val + 1 - i
         dVol_dr_00(i) = P4 * s% r(k)**2 / s% dm(k)
         if (i == 1) then
            dVol_dr_in(i) = 0.0_dp
         else
            dVol_dr_in(i) = -P4 * s% r(k + 1)**2 / s% dm(k)
         end if
         d_Pg_dVol(i) = -1.25_dp * s% Pgas(k) / s% Vol(k)
         d_Pg_dT(i) = 1.15_dp * s% Pgas(k) / s% T(k)
         d_Pg_dr_00(i) = d_Pg_dVol(i) * dVol_dr_00(i)
         d_Pg_dr_in(i) = d_Pg_dVol(i) * dVol_dr_in(i)
         dCp_dVol(i) = 0.05_dp * s% Cp(k) / s% Vol(k)
         dCp_dT(i) = 0.11_dp * s% Cp(k) / s% T(k)
         dCp_dr_00(i) = dCp_dVol(i) * dVol_dr_00(i)
         dCp_dr_in(i) = dCp_dVol(i) * dVol_dr_in(i)
         dQQ_dVol(i) = 0.03_dp * s% QQ(k) / s% Vol(k)
         dQQ_dT(i) = -0.95_dp * s% QQ(k) / s% T(k)
         dQQ_dr_00(i) = dQQ_dVol(i) * dVol_dr_00(i)
         dQQ_dr_in(i) = dQQ_dVol(i) * dVol_dr_in(i)
      end do
      dVol_dr_00(nzn_val + 1) = 0.0_dp
      dVol_dr_in(nzn_val + 1) = 0.0_dp
      d_Pg_dVol(nzn_val + 1) = 0.0_dp
      d_Pg_dT(nzn_val + 1) = 0.0_dp
      d_Pg_dr_00(nzn_val + 1) = 0.0_dp
      d_Pg_dr_in(nzn_val + 1) = 0.0_dp
      d_Pr_dVol(nzn_val + 1) = 0.0_dp
      d_Pr_der(nzn_val + 1) = 0.0_dp
      d_Pr_dr_00(nzn_val + 1) = 0.0_dp
      d_Pr_dr_in(nzn_val + 1) = 0.0_dp
   end subroutine setup_rsp_env

   subroutine emit_hp_face_cases(s, u)
      type(star_info), pointer :: s
      integer, intent(in) :: u
      integer, parameter :: nzn_val = 6
      integer :: r_idx, i, k
      logical :: iso
      character(len=24) :: cname

      do r_idx = 1, 2
         if (r_idx == 1) then
            iso = .true.
            cname = 'hp_isotropic_cancel'
         else
            iso = .false.
            cname = 'hp_non_isotropic'
         end if

         call setup_rsp_env(s, nzn_val, 1.5_dp, 1.0_dp, 1.0_dp, 1.0e2_dp, 3.0_dp, iso)

         ! On isotropic case, probe exact cancellation pairs matching #1177 (Pgas ~ Prad gives 4-ULP associativity shift)
         if (iso) then
            do k = 1, nzn_val
               i = nzn_val + 1 - k
               s% Pgas(k) = 1.0e7_dp * (1.0_dp + 0.13_dp * real(k, dp))
               s% erad(k) = 3.0_dp * (1.0e7_dp + 1.37e5_dp * real(k, dp)) * s% Vol(k)
               d_Pg_dVol(i) = -1.25_dp * s% Pgas(k) / s% Vol(k)
               d_Pg_dT(i) = 1.15_dp * s% Pgas(k) / s% T(k)
               d_Pg_dr_00(i) = d_Pg_dVol(i) * dVol_dr_00(i)
               d_Pg_dr_in(i) = d_Pg_dVol(i) * dVol_dr_in(i)
            end do
         end if

         do i = 1, nzn_val
            call calc_Prad(s, i)
         end do
         do i = 1, nzn_val
            call calc_Hp_face(s, i)
         end do

         write(u, '(A,1X,A,1X,I0)') 'HP_HDR', trim(cname), nzn_val
         do k = 1, nzn_val
            i = nzn_val + 1 - k
            write(u, '(A,1X,A,1X,I0,1X,I0,17(1X,A16))') &
               'HP_IN', trim(cname), i, k, &
               to_hex(s% r(k)), to_hex(s% m(k)), to_hex(s% cgrav(k)), &
               to_hex(s% Vol(k)), to_hex(s% Pgas(k)), to_hex(s% erad(k)), to_hex(s% f_Edd(k)), &
               to_hex(dVol_dr_00(i)), to_hex(dVol_dr_in(i)), &
               to_hex(d_Pg_dVol(i)), to_hex(d_Pg_dT(i)), to_hex(d_Pg_dr_00(i)), to_hex(d_Pg_dr_in(i)), &
               to_hex(s% Prad(k)), to_hex(d_Pr_dVol(i)), to_hex(d_Pr_der(i)), to_hex(d_Pr_dr_00(i))
            write(u, '(A,1X,A,1X,I0,1X,I0,11(1X,A16))') &
               'HP_OUT', trim(cname), i, k, &
               to_hex(d_Pr_dr_in(i)), &
               to_hex(s% Hp_face(k)), &
               to_hex(dHp_dVol_00(i)), to_hex(dHp_dVol_out(i)), &
               to_hex(dHp_dr_in(i)), to_hex(dHp_dr_00(i)), to_hex(dHp_dr_out(i)), &
               to_hex(dHp_dT_00(i)), to_hex(dHp_dT_out(i)), &
               to_hex(dHp_der_00(i)), to_hex(dHp_der_out(i))
         end do
         call init_free(s)
      end do
   end subroutine emit_hp_face_cases

   subroutine run_one_lc_suite(s, u, cname, nzn_val, alfa_val, alfac_val, alfas_val, efl0_val, nz_div_ibot, low_w_mode)
      type(star_info), pointer :: s
      integer, intent(in) :: u, nzn_val
      character(len=*), intent(in) :: cname
      real(dp), intent(in) :: alfa_val, alfac_val, alfas_val, efl0_val, nz_div_ibot
      logical, intent(in) :: low_w_mode
      integer :: i, k
      real(dp) :: Lc_00, dLc_dr_in, dLc_dr_00, dLc_dr_out, &
         dLc_dVol_00, dLc_dVol_out, dLc_dT_00, dLc_dT_out, &
         dLc_der_00, dLc_der_out, dLc_dw_00, dLc_dw_out, lc_arr_out

      call setup_rsp_env(s, nzn_val, alfa_val, alfac_val, alfas_val, efl0_val, nz_div_ibot, .true.)

      if (low_w_mode) then
         do k = 1, nzn_val
            s% RSP_w(k) = efl0_val * 0.5e-8_dp
         end do
      end if

      do i = 1, nzn_val
         call calc_Prad(s, i)
      end do
      do i = 1, nzn_val
         call calc_Hp_face(s, i)
         call calc_Y_face(s, i)
         call calc_PII_face(s, i)
      end do

      ! Override PII and dPII with deterministic nonzero values when alfa == 0
      ! or on synthetic active probe so non-zero derivatives exercise every term.
      if (.not. low_w_mode .and. alfa_val > 0.0_dp) then
         do i = 1, nzn_val
            k = nzn_val + 1 - i
            if (i > IBOTOM .and. i < nzn_val) then
               s% PII(k) = 1.25e7_dp * (1.0_dp + 0.13_dp * real(i, dp))
               dPII_dr_in(i) = -2.1e-4_dp * real(i, dp)
               dPII_dr_00(i) = 4.3e-4_dp * real(i, dp)
               dPII_dr_out(i) = -1.7e-4_dp * real(i, dp)
               dPII_dVol_00(i) = -3.7e2_dp * real(i, dp)
               dPII_dVol_out(i) = 2.9e2_dp * real(i, dp)
               dPII_dT_00(i) = 1.9e3_dp * real(i, dp)
               dPII_dT_out(i) = -1.1e3_dp * real(i, dp)
               dPII_der_00(i) = 5.3e-5_dp * real(i, dp)
               dPII_der_out(i) = -4.1e-5_dp * real(i, dp)
            end if
         end do
      end if

      write(u, '(A,1X,A,1X,I0,1X,I0,4(1X,A16))') &
         'LC_HDR', trim(cname), nzn_val, IBOTOM, &
         to_hex(alfa_val), to_hex(alfac_val), to_hex(alfas_val), to_hex(efl0_val)

      do k = 1, nzn_val
         i = nzn_val + 1 - k
         write(u, '(A,1X,A,1X,I0,1X,I0,15(1X,A16))') &
            'LC_ZONE', trim(cname), i, k, &
            to_hex(s% r(k)), to_hex(s% Vol(k)), to_hex(s% T(k)), to_hex(s% RSP_w(k)), &
            to_hex(s% PII(k)), to_hex(dVol_dr_00(i)), to_hex(dVol_dr_in(i)), &
            to_hex(dPII_dr_in(i)), to_hex(dPII_dr_00(i)), to_hex(dPII_dr_out(i)), &
            to_hex(dPII_dVol_00(i)), to_hex(dPII_dVol_out(i)), &
            to_hex(dPII_dT_00(i)), to_hex(dPII_dT_out(i)), &
            to_hex(dPII_der_00(i))
         write(u, '(A,1X,A,1X,I0,1X,I0,1(1X,A16))') &
            'LC_ZONE2', trim(cname), i, k, to_hex(dPII_der_out(i))
      end do

      do i = 0, nzn_val
         call calc_Lc(s, i, Lc_00, &
            dLc_dr_in, dLc_dr_00, dLc_dr_out, &
            dLc_dVol_00, dLc_dVol_out, &
            dLc_dT_00, dLc_dT_out, &
            dLc_der_00, dLc_der_out, &
            dLc_dw_00, dLc_dw_out)
         if (i > 0) then
            k = nzn_val + 1 - i
            lc_arr_out = s% Lc(k)
         else
            lc_arr_out = 0.0_dp
         end if
         write(u, '(A,1X,A,1X,I0,13(1X,A16))') &
            'LC_OUT', trim(cname), i, &
            to_hex(Lc_00), to_hex(lc_arr_out), &
            to_hex(dLc_dr_in), to_hex(dLc_dr_00), to_hex(dLc_dr_out), &
            to_hex(dLc_dVol_00), to_hex(dLc_dVol_out), &
            to_hex(dLc_dT_00), to_hex(dLc_dT_out), &
            to_hex(dLc_der_00), to_hex(dLc_der_out), &
            to_hex(dLc_dw_00), to_hex(dLc_dw_out)
      end do

      call init_free(s)
   end subroutine run_one_lc_suite

   subroutine emit_calc_lc_cases(s, u)
      type(star_info), pointer :: s
      integer, intent(in) :: u

      ! Active interior + IBOTOM=2 + surface I=NZN + edge I=NZN-1 (dLc_dw_out=0)
      call run_one_lc_suite(s, u, 'lc_active', 6, 1.5_dp, 1.0_dp, 1.0_dp, 1.0e2_dp, 3.0_dp, .false.)
      ! ALFA = 0 guard with IBOTOM = 1 (nz_div_ibotom = 6.0)
      call run_one_lc_suite(s, u, 'lc_zero_alfa', 6, 0.0_dp, 1.0_dp, 1.0_dp, 1.0e2_dp, 6.0_dp, .false.)
      ! Low RSP_w < EFL0 * 1e-8 guard with IBOTOM = 1 (nz_div_ibotom = 6.0)
      call run_one_lc_suite(s, u, 'lc_low_w', 6, 1.5_dp, 1.0_dp, 1.0_dp, 1.0e2_dp, 6.0_dp, .true.)
   end subroutine emit_calc_lc_cases

end program star_1177_oracle
