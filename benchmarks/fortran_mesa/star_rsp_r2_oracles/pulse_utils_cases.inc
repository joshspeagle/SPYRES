! SPDX-License-Identifier: GPL-3.0-or-later
!
! MESA 26.4.1 star RSP / pulse round-2 oracle sections owned by the pulse_utils
! helper (#1575). This file is INCLUDEd inside the `contains` section of
! gen_star_rsp_r2_oracles.f90 and may use the host emit helpers
! (emit_real, emit_int, fk, fi, realloc1) and host star pointer `s`.

   subroutine emit_pulse_utils_cases()
      call emit_pu_segment_cases()
      call emit_pu_eval_face_cases()
      call emit_pu_eval_face_x_cases()
      call emit_pu_eval_face_a_ast_cases()
      call emit_pu_eval_face_rho_cases()
      call emit_pu_eval_center_cases()
      call emit_pu_eval_center_x_cases()
      call emit_pu_eval_center_rho_cases()
      call emit_pu_eval_center_d2_cases()
   end subroutine emit_pulse_utils_cases

   subroutine pu_realloc2_xa(pu_sp, pu_nz)
      integer, intent(in) :: pu_sp, pu_nz
      if (associated(s% xa)) deallocate(s% xa)
      allocate(s% xa(pu_sp, pu_nz))
      s% xa = 0d0
   end subroutine pu_realloc2_xa

   subroutine run_pu_seg_case(pu_cid, pu_nz, pu_add_dp, pu_incl_last, &
         pu_thresh, pu_max_dp, pu_mu, pu_peos)
      use pulse_utils, only: set_segment_indices
      character(len=*), intent(in) :: pu_cid
      integer, intent(in) :: pu_nz, pu_max_dp
      logical, intent(in) :: pu_add_dp, pu_incl_last
      real(dp), intent(in) :: pu_thresh, pu_mu(pu_nz), pu_peos(pu_nz)
      integer, allocatable :: pu_ka(:), pu_kb(:)
      integer :: pu_k, pu_nsg

      s% nz = pu_nz
      call realloc1(s% r, pu_nz)
      call realloc1(s% mu, pu_nz)
      call realloc1(s% Peos, pu_nz)
      s% r = 1d11
      s% mu(1:pu_nz) = pu_mu(1:pu_nz)
      s% Peos(1:pu_nz) = pu_peos(1:pu_nz)
      s% add_double_points_to_pulse_data = pu_add_dp
      s% threshold_grad_mu_for_double_point = pu_thresh
      s% max_number_of_double_points = pu_max_dp

      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      call emit_int(pu_cid, 'in', 'add_double_points_to_pulse_data', &
         merge(1, 0, pu_add_dp))
      call emit_int(pu_cid, 'in', 'include_last_face', &
         merge(1, 0, pu_incl_last))
      call emit_real(pu_cid, 'in', 'threshold_grad_mu_for_double_point', &
         pu_thresh)
      call emit_int(pu_cid, 'in', 'max_number_of_double_points', pu_max_dp)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('mu', pu_k), pu_mu(pu_k))
         call emit_real(pu_cid, 'in', fk('Peos', pu_k), pu_peos(pu_k))
      end do

      call set_segment_indices(s, pu_ka, pu_kb, pu_incl_last)
      pu_nsg = size(pu_ka)
      call emit_int(pu_cid, 'out', 'n_sg', pu_nsg)
      do pu_k = 1, pu_nsg
         call emit_int(pu_cid, 'out', fi('k_a', pu_k), pu_ka(pu_k))
         call emit_int(pu_cid, 'out', fi('k_b', pu_k), pu_kb(pu_k))
      end do
   end subroutine run_pu_seg_case

   subroutine emit_pu_segment_cases()
      real(dp) :: pu_mu12(12), pu_p12(12), pu_mu6(6), pu_p6(6)
      real(dp) :: pu_mu8(8), pu_p8(8)
      integer :: pu_k

      do pu_k = 1, 12
         pu_p12(pu_k) = 1.0d12 * exp(0.35d0 * real(pu_k, dp))
      end do
      ! Jumps at k=3 (+), k=6 (-), k=9 (below 0.5), k=12 (large, last face).
      pu_mu12 = [ &
         0.60d0, 0.61d0, 0.90d0, 0.91d0, 0.92d0, 0.65d0, &
         0.66d0, 0.67d0, 0.78d0, 0.79d0, 0.80d0, 1.80d0 ]

      call run_pu_seg_case('pu_seg_off', 12, .false., .true., 1.0d0, 0, &
         pu_mu12, pu_p12)
      call run_pu_seg_case('pu_seg_nolast_unlim', 12, .true., .false., &
         0.5d0, 0, pu_mu12, pu_p12)
      call run_pu_seg_case('pu_seg_last_unlim', 12, .true., .true., &
         0.5d0, 0, pu_mu12, pu_p12)
      ! Capped to top 2 double points with threshold 0.2 (several faces exceed).
      call run_pu_seg_case('pu_seg_capped', 12, .true., .true., &
         0.2d0, 2, pu_mu12, pu_p12)

      do pu_k = 1, 6
         pu_p6(pu_k) = 1.0d10 * exp(0.25d0 * real(pu_k, dp))
      end do
      pu_mu6 = [0.60d0, 0.80d0, 0.81d0, 1.10d0, 1.11d0, 1.50d0]
      call run_pu_seg_case('pu_seg_cap_gt_nz', 6, .true., .true., &
         0.3d0, 10, pu_mu6, pu_p6)

      do pu_k = 1, 8
         pu_p8(pu_k) = 1.0d11 * exp(0.4d0 * real(pu_k, dp))
         pu_mu8(pu_k) = 0.6d0 + 0.01d0 * real(pu_k, dp)
      end do
      call run_pu_seg_case('pu_seg_none_above', 8, .true., .true., &
         100.0d0, 3, pu_mu8, pu_p8)
   end subroutine emit_pu_segment_cases

   subroutine emit_pu_eval_face_cases()
      use pulse_utils, only: eval_face
      character(len=32) :: pu_cid
      real(dp) :: pu_dq(10), pu_v(10), pu_val, pu_lo, pu_hi
      integer :: pu_k, pu_ka, pu_kb, pu_nz

      pu_nz = 10
      pu_dq = [0.05d0, 0.08d0, 0.12d0, 0.15d0, 0.11d0, 0.09d0, 0.13d0, &
               0.10d0, 0.07d0, 0.10d0]
      pu_v  = [1.2d0, 2.5d0, 4.1d0, 3.8d0, 6.4d0, 5.9d0, 8.2d0, 7.1d0, &
               9.5d0, 11.3d0]

      ! 1. Multi-cell segment k_a=2, k_b=8 (covers k_a, k_a+1, interp_val_to_pt, k_b, k_b+1)
      pu_cid = 'pu_ef_multi'
      pu_ka = 2; pu_kb = 8
      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      call emit_int(pu_cid, 'in', 'k_a', pu_ka)
      call emit_int(pu_cid, 'in', 'k_b', pu_kb)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('dq', pu_k), pu_dq(pu_k))
         call emit_real(pu_cid, 'in', fk('v', pu_k), pu_v(pu_k))
      end do
      do pu_k = pu_ka, pu_kb + 1
         pu_val = eval_face(pu_dq, pu_v, pu_k, pu_ka, pu_kb)
         call emit_real(pu_cid, 'out', fk('v_face', pu_k), pu_val)
      end do

      ! 2. Two-cell segment k_a=2, k_b=3
      pu_cid = 'pu_ef_two'
      pu_ka = 2; pu_kb = 3
      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      call emit_int(pu_cid, 'in', 'k_a', pu_ka)
      call emit_int(pu_cid, 'in', 'k_b', pu_kb)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('dq', pu_k), pu_dq(pu_k))
         call emit_real(pu_cid, 'in', fk('v', pu_k), pu_v(pu_k))
      end do
      do pu_k = pu_ka, pu_kb + 1
         pu_val = eval_face(pu_dq, pu_v, pu_k, pu_ka, pu_kb)
         call emit_real(pu_cid, 'out', fk('v_face', pu_k), pu_val)
      end do

      ! 3. Single-cell segment k_a=5, k_b=5
      pu_cid = 'pu_ef_single'
      pu_ka = 5; pu_kb = 5
      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      call emit_int(pu_cid, 'in', 'k_a', pu_ka)
      call emit_int(pu_cid, 'in', 'k_b', pu_kb)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('dq', pu_k), pu_dq(pu_k))
         call emit_real(pu_cid, 'in', fk('v', pu_k), pu_v(pu_k))
      end do
      do pu_k = pu_ka, pu_kb + 1
         pu_val = eval_face(pu_dq, pu_v, pu_k, pu_ka, pu_kb)
         call emit_real(pu_cid, 'out', fk('v_face', pu_k), pu_val)
      end do

      ! 4. Optional v_lo / v_hi limits
      pu_cid = 'pu_ef_limits'
      pu_ka = 1; pu_kb = 6
      pu_lo = 3.0d0; pu_hi = 7.0d0
      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      call emit_int(pu_cid, 'in', 'k_a', pu_ka)
      call emit_int(pu_cid, 'in', 'k_b', pu_kb)
      call emit_real(pu_cid, 'in', 'v_lo', pu_lo)
      call emit_real(pu_cid, 'in', 'v_hi', pu_hi)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('dq', pu_k), pu_dq(pu_k))
         call emit_real(pu_cid, 'in', fk('v', pu_k), pu_v(pu_k))
      end do
      do pu_k = pu_ka, pu_kb + 1
         call emit_real(pu_cid, 'out', fk('v_lo_only', pu_k), &
            eval_face(pu_dq, pu_v, pu_k, pu_ka, pu_kb, v_lo=pu_lo))
         call emit_real(pu_cid, 'out', fk('v_hi_only', pu_k), &
            eval_face(pu_dq, pu_v, pu_k, pu_ka, pu_kb, v_hi=pu_hi))
         call emit_real(pu_cid, 'out', fk('v_both', pu_k), &
            eval_face(pu_dq, pu_v, pu_k, pu_ka, pu_kb, v_lo=pu_lo, v_hi=pu_hi))
      end do
   end subroutine emit_pu_eval_face_cases

   subroutine emit_pu_eval_face_x_cases()
      use pulse_utils, only: eval_face_X
      character(len=32) :: pu_cid
      integer :: pu_nz, pu_sp, pu_ka, pu_kb, pu_k, pu_i
      real(dp) :: pu_dq(8), pu_xa(3, 8)

      pu_nz = 8; pu_sp = 3
      s% nz = pu_nz; s% species = pu_sp
      call realloc1(s% dq, pu_nz)
      call pu_realloc2_xa(pu_sp, pu_nz)
      pu_dq = [0.06d0, 0.11d0, 0.14d0, 0.17d0, 0.15d0, 0.12d0, 0.13d0, 0.12d0]
      ! Include boundary values that extrapolate < 0 and > 1 to exercise clamping.
      pu_xa(1, :) = [0.75d0, 0.92d0, 0.55d0, 0.40d0, 0.25d0, 0.12d0, 0.02d0, 0.01d0]
      pu_xa(2, :) = [0.24d0, 0.07d0, 0.43d0, 0.58d0, 0.72d0, 0.85d0, 0.96d0, 0.98d0]
      pu_xa(3, :) = [0.01d0, 0.01d0, 0.02d0, 0.02d0, 0.03d0, 0.03d0, 0.02d0, 0.01d0]
      s% dq(1:pu_nz) = pu_dq
      s% xa(1:pu_sp, 1:pu_nz) = pu_xa

      pu_cid = 'pu_efx_multi'
      pu_ka = 2; pu_kb = 7
      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      call emit_int(pu_cid, 'in', 'species', pu_sp)
      call emit_int(pu_cid, 'in', 'k_a', pu_ka)
      call emit_int(pu_cid, 'in', 'k_b', pu_kb)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('dq', pu_k), pu_dq(pu_k))
         do pu_i = 1, pu_sp
            call emit_real(pu_cid, 'in', &
               fk('xa_' // char(48 + pu_i), pu_k), pu_xa(pu_i, pu_k))
         end do
      end do
      do pu_k = pu_ka, pu_kb + 1
         call emit_real(pu_cid, 'out', fk('x_i0', pu_k), &
            eval_face_X(s, 0, pu_k, pu_ka, pu_kb))
         call emit_real(pu_cid, 'out', fk('x_i1', pu_k), &
            eval_face_X(s, 1, pu_k, pu_ka, pu_kb))
         call emit_real(pu_cid, 'out', fk('x_i2', pu_k), &
            eval_face_X(s, 2, pu_k, pu_ka, pu_kb))
         call emit_real(pu_cid, 'out', fk('x_i3', pu_k), &
            eval_face_X(s, 3, pu_k, pu_ka, pu_kb))
      end do

      pu_cid = 'pu_efx_single'
      pu_ka = 4; pu_kb = 4
      ! Also test clamping on single-cell out-of-range xa
      s% xa(1, 4) = 1.05d0
      s% xa(2, 4) = -0.05d0
      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      call emit_int(pu_cid, 'in', 'species', pu_sp)
      call emit_int(pu_cid, 'in', 'k_a', pu_ka)
      call emit_int(pu_cid, 'in', 'k_b', pu_kb)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('dq', pu_k), s% dq(pu_k))
         do pu_i = 1, pu_sp
            call emit_real(pu_cid, 'in', &
               fk('xa_' // char(48 + pu_i), pu_k), s% xa(pu_i, pu_k))
         end do
      end do
      do pu_k = pu_ka, pu_kb + 1
         call emit_real(pu_cid, 'out', fk('x_i0', pu_k), &
            eval_face_X(s, 0, pu_k, pu_ka, pu_kb))
         call emit_real(pu_cid, 'out', fk('x_i1', pu_k), &
            eval_face_X(s, 1, pu_k, pu_ka, pu_kb))
         call emit_real(pu_cid, 'out', fk('x_i2', pu_k), &
            eval_face_X(s, 2, pu_k, pu_ka, pu_kb))
      end do
   end subroutine emit_pu_eval_face_x_cases

   subroutine emit_pu_eval_face_a_ast_cases()
      use pulse_utils, only: eval_face_A_ast
      character(len=32) :: pu_cid
      integer :: pu_nz, pu_ka, pu_kb, pu_k

      pu_nz = 10
      s% nz = pu_nz
      s% calculate_Brunt_N2 = .true.
      call realloc1(s% dq, pu_nz)
      call realloc1(s% brunt_N2, pu_nz)
      call realloc1(s% r, pu_nz)
      call realloc1(s% grav, pu_nz)
      do pu_k = 1, pu_nz
         s% dq(pu_k) = 0.08d0 + 0.005d0 * real(pu_k, dp)
         s% r(pu_k) = 7.0d10 - 5.0d9 * real(pu_k - 1, dp)
         s% grav(pu_k) = 2.7d4 * (1.0d0 + 0.15d0 * real(pu_k, dp))
         s% brunt_N2(pu_k) = 1.0d-5 * (0.5d0 + 0.3d0 * real(pu_k, dp) &
            - 0.04d0 * real(pu_k * pu_k, dp))
      end do

      pu_cid = 'pu_efa_multi'
      pu_ka = 2; pu_kb = 7
      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      call emit_int(pu_cid, 'in', 'k_a', pu_ka)
      call emit_int(pu_cid, 'in', 'k_b', pu_kb)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('dq', pu_k), s% dq(pu_k))
         call emit_real(pu_cid, 'in', fk('brunt_N2', pu_k), s% brunt_N2(pu_k))
         call emit_real(pu_cid, 'in', fk('r', pu_k), s% r(pu_k))
         call emit_real(pu_cid, 'in', fk('grav', pu_k), s% grav(pu_k))
      end do
      do pu_k = pu_ka, pu_kb + 1
         call emit_real(pu_cid, 'out', fk('A_ast', pu_k), &
            eval_face_A_ast(s, pu_k, pu_ka, pu_kb))
      end do

      pu_cid = 'pu_efa_single'
      pu_ka = 4; pu_kb = 4
      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      call emit_int(pu_cid, 'in', 'k_a', pu_ka)
      call emit_int(pu_cid, 'in', 'k_b', pu_kb)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('dq', pu_k), s% dq(pu_k))
         call emit_real(pu_cid, 'in', fk('brunt_N2', pu_k), s% brunt_N2(pu_k))
         call emit_real(pu_cid, 'in', fk('r', pu_k), s% r(pu_k))
         call emit_real(pu_cid, 'in', fk('grav', pu_k), s% grav(pu_k))
      end do
      do pu_k = pu_ka, pu_kb + 1
         call emit_real(pu_cid, 'out', fk('A_ast', pu_k), &
            eval_face_A_ast(s, pu_k, pu_ka, pu_kb))
      end do
   end subroutine emit_pu_eval_face_a_ast_cases

   subroutine emit_pu_eval_face_rho_cases()
      use pulse_utils, only: eval_face_rho
      character(len=32) :: pu_cid
      integer :: pu_nz, pu_ka, pu_kb, pu_k

      pu_nz = 8
      s% nz = pu_nz
      call realloc1(s% rho, pu_nz)
      call realloc1(s% r, pu_nz)
      call realloc1(s% rmid, pu_nz)
      call realloc1(s% dm, pu_nz)
      do pu_k = 1, pu_nz
         s% r(pu_k) = 7.0d10 - 6.0d9 * real(pu_k - 1, dp)
         s% rmid(pu_k) = s% r(pu_k) - 3.0d9
         s% dm(pu_k) = 1.5d32 * (1.0d0 - 0.05d0 * real(pu_k, dp))
         s% rho(pu_k) = 0.2d0 * exp(0.45d0 * real(pu_k, dp))
      end do

      pu_cid = 'pu_efr_multi'
      pu_ka = 2; pu_kb = 6
      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      call emit_int(pu_cid, 'in', 'k_a', pu_ka)
      call emit_int(pu_cid, 'in', 'k_b', pu_kb)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('rho', pu_k), s% rho(pu_k))
         call emit_real(pu_cid, 'in', fk('r', pu_k), s% r(pu_k))
         call emit_real(pu_cid, 'in', fk('rmid', pu_k), s% rmid(pu_k))
         call emit_real(pu_cid, 'in', fk('dm', pu_k), s% dm(pu_k))
      end do
      do pu_k = pu_ka, pu_kb + 1
         call emit_real(pu_cid, 'out', fk('rho_face', pu_k), &
            eval_face_rho(s, pu_k, pu_ka, pu_kb))
      end do

      pu_cid = 'pu_efr_single'
      pu_ka = 3; pu_kb = 3
      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      call emit_int(pu_cid, 'in', 'k_a', pu_ka)
      call emit_int(pu_cid, 'in', 'k_b', pu_kb)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('rho', pu_k), s% rho(pu_k))
         call emit_real(pu_cid, 'in', fk('r', pu_k), s% r(pu_k))
         call emit_real(pu_cid, 'in', fk('rmid', pu_k), s% rmid(pu_k))
         call emit_real(pu_cid, 'in', fk('dm', pu_k), s% dm(pu_k))
      end do
      do pu_k = pu_ka, pu_kb + 1
         call emit_real(pu_cid, 'out', fk('rho_face', pu_k), &
            eval_face_rho(s, pu_k, pu_ka, pu_kb))
      end do
   end subroutine emit_pu_eval_face_rho_cases

   subroutine emit_pu_eval_center_cases()
      use pulse_utils, only: eval_center
      character(len=32) :: pu_cid
      integer :: pu_nz, pu_ka, pu_kb, pu_k
      real(dp) :: pu_r(8), pu_v(8), pu_lo, pu_hi

      pu_nz = 8
      do pu_k = 1, pu_nz
         pu_r(pu_k) = 5.0d10 - 5.5d9 * real(pu_k - 1, dp)
         pu_v(pu_k) = 1.0d7 * (1.0d0 + 0.15d0 * real(pu_k, dp))
      end do

      pu_cid = 'pu_ec_multi'
      pu_ka = 3; pu_kb = 8
      pu_lo = 2.15d7; pu_hi = 2.30d7
      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      call emit_int(pu_cid, 'in', 'k_a', pu_ka)
      call emit_int(pu_cid, 'in', 'k_b', pu_kb)
      call emit_real(pu_cid, 'in', 'v_lo', pu_lo)
      call emit_real(pu_cid, 'in', 'v_hi', pu_hi)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('r', pu_k), pu_r(pu_k))
         call emit_real(pu_cid, 'in', fk('v', pu_k), pu_v(pu_k))
      end do
      call emit_real(pu_cid, 'out', 'v_center', &
         eval_center(pu_r, pu_v, pu_ka, pu_kb))
      call emit_real(pu_cid, 'out', 'v_center_lo', &
         eval_center(pu_r, pu_v, pu_ka, pu_kb, v_lo=pu_lo))
      call emit_real(pu_cid, 'out', 'v_center_hi', &
         eval_center(pu_r, pu_v, pu_ka, pu_kb, v_hi=pu_hi))
      call emit_real(pu_cid, 'out', 'v_center_both', &
         eval_center(pu_r, pu_v, pu_ka, pu_kb, v_lo=pu_lo, v_hi=pu_hi))

      pu_cid = 'pu_ec_single'
      pu_ka = 5; pu_kb = 5
      pu_lo = 1.8d7; pu_hi = 1.7d7
      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      call emit_int(pu_cid, 'in', 'k_a', pu_ka)
      call emit_int(pu_cid, 'in', 'k_b', pu_kb)
      call emit_real(pu_cid, 'in', 'v_lo', pu_lo)
      call emit_real(pu_cid, 'in', 'v_hi', pu_hi)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('r', pu_k), pu_r(pu_k))
         call emit_real(pu_cid, 'in', fk('v', pu_k), pu_v(pu_k))
      end do
      call emit_real(pu_cid, 'out', 'v_center', &
         eval_center(pu_r, pu_v, pu_ka, pu_kb))
      call emit_real(pu_cid, 'out', 'v_center_lo', &
         eval_center(pu_r, pu_v, pu_ka, pu_kb, v_lo=pu_lo))
      call emit_real(pu_cid, 'out', 'v_center_hi', &
         eval_center(pu_r, pu_v, pu_ka, pu_kb, v_hi=pu_hi))
   end subroutine emit_pu_eval_center_cases

   subroutine emit_pu_eval_center_x_cases()
      use pulse_utils, only: eval_center_X
      character(len=32) :: pu_cid
      integer :: pu_nz, pu_sp, pu_ka, pu_kb, pu_k, pu_i

      pu_nz = 8; pu_sp = 3
      s% nz = pu_nz; s% species = pu_sp
      call realloc1(s% rmid, pu_nz)
      call pu_realloc2_xa(pu_sp, pu_nz)
      do pu_k = 1, pu_nz
         s% rmid(pu_k) = 5.0d10 - 5.5d9 * real(pu_k - 1, dp)
      end do
      ! Species 1 extrapolates > 1, species 2 < 0, species 3 stays in (0, 1)
      s% xa(1, :) = [0.70d0, 0.72d0, 0.75d0, 0.78d0, 0.82d0, 0.86d0, 0.92d0, 0.99d0]
      s% xa(2, :) = [0.28d0, 0.26d0, 0.23d0, 0.20d0, 0.16d0, 0.12d0, 0.07d0, 0.005d0]
      s% xa(3, :) = [0.02d0, 0.02d0, 0.02d0, 0.02d0, 0.02d0, 0.02d0, 0.01d0, 0.005d0]

      pu_cid = 'pu_ecx_multi'
      pu_ka = 3; pu_kb = 8
      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      call emit_int(pu_cid, 'in', 'species', pu_sp)
      call emit_int(pu_cid, 'in', 'k_a', pu_ka)
      call emit_int(pu_cid, 'in', 'k_b', pu_kb)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('rmid', pu_k), s% rmid(pu_k))
         do pu_i = 1, pu_sp
            call emit_real(pu_cid, 'in', &
               fk('xa_' // char(48 + pu_i), pu_k), s% xa(pu_i, pu_k))
         end do
      end do
      call emit_real(pu_cid, 'out', 'x_i0', eval_center_X(s, 0, pu_ka, pu_kb))
      call emit_real(pu_cid, 'out', 'x_i1', eval_center_X(s, 1, pu_ka, pu_kb))
      call emit_real(pu_cid, 'out', 'x_i2', eval_center_X(s, 2, pu_ka, pu_kb))
      call emit_real(pu_cid, 'out', 'x_i3', eval_center_X(s, 3, pu_ka, pu_kb))

      pu_cid = 'pu_ecx_single'
      pu_ka = 5; pu_kb = 5
      s% xa(1, 5) = 1.05d0
      s% xa(2, 5) = -0.02d0
      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      call emit_int(pu_cid, 'in', 'species', pu_sp)
      call emit_int(pu_cid, 'in', 'k_a', pu_ka)
      call emit_int(pu_cid, 'in', 'k_b', pu_kb)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('rmid', pu_k), s% rmid(pu_k))
         do pu_i = 1, pu_sp
            call emit_real(pu_cid, 'in', &
               fk('xa_' // char(48 + pu_i), pu_k), s% xa(pu_i, pu_k))
         end do
      end do
      call emit_real(pu_cid, 'out', 'x_i0', eval_center_X(s, 0, pu_ka, pu_kb))
      call emit_real(pu_cid, 'out', 'x_i1', eval_center_X(s, 1, pu_ka, pu_kb))
      call emit_real(pu_cid, 'out', 'x_i2', eval_center_X(s, 2, pu_ka, pu_kb))
      call emit_real(pu_cid, 'out', 'x_i3', eval_center_X(s, 3, pu_ka, pu_kb))
   end subroutine emit_pu_eval_center_x_cases

   subroutine emit_pu_eval_center_rho_cases()
      use pulse_utils, only: eval_center_rho
      character(len=32) :: pu_cid
      integer :: pu_nz, pu_kb, pu_k

      pu_nz = 8
      s% nz = pu_nz
      call realloc1(s% rmid, pu_nz)
      call realloc1(s% rho, pu_nz)
      call realloc1(s% m, pu_nz)
      call realloc1(s% dm, pu_nz)
      do pu_k = 1, pu_nz
         s% rmid(pu_k) = 4.0d10 - 4.5d9 * real(pu_k - 1, dp)
         s% rho(pu_k) = 1.0d1 + 1.5d1 * real(pu_k, dp)
         s% dm(pu_k) = 1.0d31 * (1.0d0 - 0.08d0 * real(pu_k, dp))
         s% m(pu_k) = 2.0d32 - 2.0d31 * real(pu_k - 1, dp)
      end do

      pu_cid = 'pu_ecr_core'
      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('rmid', pu_k), s% rmid(pu_k))
         call emit_real(pu_cid, 'in', fk('rho', pu_k), s% rho(pu_k))
         call emit_real(pu_cid, 'in', fk('m', pu_k), s% m(pu_k))
         call emit_real(pu_cid, 'in', fk('dm', pu_k), s% dm(pu_k))
      end do
      pu_kb = 8
      call emit_int(pu_cid, 'in', 'k_b_8', pu_kb)
      call emit_real(pu_cid, 'out', 'rho_c_8', eval_center_rho(s, pu_kb))
      pu_kb = 5
      call emit_int(pu_cid, 'in', 'k_b_5', pu_kb)
      call emit_real(pu_cid, 'out', 'rho_c_5', eval_center_rho(s, pu_kb))
   end subroutine emit_pu_eval_center_rho_cases

   subroutine emit_pu_eval_center_d2_cases()
      use pulse_utils, only: eval_center_d2
      character(len=32) :: pu_cid
      integer :: pu_nz, pu_k
      real(dp) :: pu_r(8), pu_v(8)

      pu_nz = 8
      do pu_k = 1, pu_nz
         pu_r(pu_k) = 5.0d10 - 5.5d9 * real(pu_k - 1, dp)
         pu_v(pu_k) = 1.0d7 * (1.0d0 + 0.15d0 * real(pu_k, dp))
      end do

      pu_cid = 'pu_ecd2_all'
      call emit_int(pu_cid, 'in', 'nz', pu_nz)
      do pu_k = 1, pu_nz
         call emit_real(pu_cid, 'in', fk('r', pu_k), pu_r(pu_k))
         call emit_real(pu_cid, 'in', fk('v', pu_k), pu_v(pu_k))
      end do
      call emit_real(pu_cid, 'out', 'd2_single', &
         eval_center_d2(pu_r, pu_v, 6, 6))
      call emit_real(pu_cid, 'out', 'd2_seg3_8', &
         eval_center_d2(pu_r, pu_v, 3, 8))
      call emit_real(pu_cid, 'out', 'd2_seg1_4', &
         eval_center_d2(pu_r, pu_v, 1, 4))
   end subroutine emit_pu_eval_center_d2_cases
