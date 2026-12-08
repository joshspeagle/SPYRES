! SPDX-License-Identifier: GPL-3.0-or-later
! MESA 26.4.1 `interp_2d` Round-2-A shotgun IEEE-754 hex oracle generator (#1589).
!
! Exercises all 81 callable routines across `interp_2d` (excluding only
! `bicub_sg::bcspeval` which passes literal `0, 0` to `bcspevxy`, #1409)
! and emits big-endian IEEE-754 `Z16.16` hex rows (`f32` zero-extended in
! the low 32 bits, `i32` zero-extended in the low 32 bits).

program gen_interp_2d_r2_oracles
   use iso_fortran_env, only: int32, int64
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init, exp, sin, cos
   use interp_2d_lib_db
   use interp_2d_lib_sg
   use bicub_db
   use bicub_sg
   use bipm_db
   use bipm_sg

   implicit none
   character(len=256) :: out_path, mesa_dir_str, sdk_ver_str
   integer :: narg, u, ierr, row_id

   narg = command_argument_count()
   if (narg >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_interp_2d_r2_oracles.tsv'
   end if

   call get_environment_variable('MESA_DIR', mesa_dir_str)
   if (len_trim(mesa_dir_str) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver_str)
   if (len_trim(sdk_ver_str) == 0) sdk_ver_str = 'unknown'

   call const_init(mesa_dir_str, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'

   write(u, '(A)') '# MESA_26_4_1 interp_2d Round-2-A IEEE-754 hex oracles (#1589)'
   write(u, '(A)') '# mesa_version_number=r26.4.1'
   write(u, '(A)') '# mesa_git_tag=26.4.1'
   write(u, '(A)') '# mesa_git_commit=c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A,A)') '# mesasdk_version=', trim(sdk_ver_str)
   write(u, '(A)') '# math_backend=CRMATH'
   write(u, '(A)') '# driver=benchmarks/fortran_mesa/interp_2d_r2_oracles/gen_interp_2d_r2_oracles.f90'
   write(u, '(A)') 'row_id'//char(9)//'section'//char(9)//'label'//char(9)// &
      'kind'//char(9)//'out_name'//char(9)//'hex64'//char(9)//'decimal'

   row_id = 0
   call emit_bicub_1d_and_utils(u, row_id)
   call emit_bicub_2d_db(u, row_id)
   call emit_bicub_2d_sg(u, row_id)
   call emit_bipm(u, row_id)
   call emit_akima(u, row_id)
   call emit_renka(u, row_id)

   close(u)
   write(*, '(A,I0,A,A)') 'Wrote ', row_id, ' oracle rows to ', trim(out_path)

contains

   function hex_dp(x) result(s)
      real(dp), intent(in) :: x
      character(len=16) :: s
      integer(int64) :: b
      b = transfer(x, b)
      write(s, '(Z16.16)') b
   end function hex_dp

   function hex_sp(x) result(s)
      real, intent(in) :: x
      character(len=16) :: s
      integer(int32) :: b32
      integer(int64) :: b64
      b32 = transfer(x, b32)
      b64 = iand(int(b32, int64), int(z'FFFFFFFF', int64))
      write(s, '(Z16.16)') b64
   end function hex_sp

   function hex_i32(k) result(s)
      integer, intent(in) :: k
      character(len=16) :: s
      integer(int64) :: b64
      b64 = iand(int(k, int64), int(z'FFFFFFFF', int64))
      write(s, '(Z16.16)') b64
   end function hex_i32

   subroutine w_dp(u, row_id, sec, lbl, oname, val)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      character(len=*), intent(in) :: sec, lbl, oname
      real(dp), intent(in) :: val
      row_id = row_id + 1
      write(u, '(I0,A,A,A,A,A,A,A,A,A,A,A,ES24.16E3)') &
         row_id, char(9), trim(sec), char(9), trim(lbl), char(9), 'f64', &
         char(9), trim(oname), char(9), hex_dp(val), char(9), val
   end subroutine w_dp

   subroutine w_sp(u, row_id, sec, lbl, oname, val)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      character(len=*), intent(in) :: sec, lbl, oname
      real, intent(in) :: val
      row_id = row_id + 1
      write(u, '(I0,A,A,A,A,A,A,A,A,A,A,A,ES16.8E2)') &
         row_id, char(9), trim(sec), char(9), trim(lbl), char(9), 'f32', &
         char(9), trim(oname), char(9), hex_sp(val), char(9), val
   end subroutine w_sp

   subroutine w_i32(u, row_id, sec, lbl, oname, val)
      integer, intent(in) :: u, val
      integer, intent(inout) :: row_id
      character(len=*), intent(in) :: sec, lbl, oname
      row_id = row_id + 1
      write(u, '(I0,A,A,A,A,A,A,A,A,A,A,A,I0)') &
         row_id, char(9), trim(sec), char(9), trim(lbl), char(9), 'i32', &
         char(9), trim(oname), char(9), hex_i32(val), char(9), val
   end subroutine w_i32

   subroutine emit_bicub_1d_and_utils(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id

      integer :: ier, ilinx, idx, ibc1, ibc2, k
      real(dp) :: xd7(7), xd3(3), xd2(2), xd_bad(4), xd_tol(5)
      real(dp) :: fspl2(2, 7), fspl4(4, 7), wk(20)
      real :: xs7(7), xs3(3), xs2(2), xs_bad(4), xs_tol(5)
      real :: fspl2_s(2, 7), fspl4_s(4, 7), wk_s(20)
      character(len=40) :: lbl
      integer :: bc_pairs(2, 9)

      ! 1. ibc_ck_db / ibc_ck
      ier = 0
      call ibc_ck_db(-1, 'test', 'x', -1, 7, ier)
      call w_i32(u, row_id, 'ibc_ck_db', 'm1_ok', 'ier', ier)
      ier = 0
      call ibc_ck_db(-2, 'test', 'x', -1, 7, ier)
      call w_i32(u, row_id, 'ibc_ck_db', 'm2_err', 'ier', ier)
      ier = 0
      call ibc_ck_db(8, 'test', 'x', -1, 7, ier)
      call w_i32(u, row_id, 'ibc_ck_db', '8_err', 'ier', ier)

      ier = 0
      call ibc_ck(7, 'test', 'x', 0, 7, ier)
      call w_i32(u, row_id, 'ibc_ck_sg', '7_ok', 'ier', ier)
      ier = 0
      call ibc_ck(-1, 'test', 'x', 0, 7, ier)
      call w_i32(u, row_id, 'ibc_ck_sg', 'm1_err', 'ier', ier)

      ! 2. splinck_db / splinck
      xd7 = [0.0_dp, 0.2_dp, 0.5_dp, 1.1_dp, 1.8_dp, 2.7_dp, 4.0_dp]
      xd_tol = [0.0_dp, 1.0005_dp, 2.0_dp, 3.0_dp, 4.0_dp]
      xd_bad = [0.0_dp, 1.0_dp, 1.0_dp, 2.0_dp]
      call splinck_db(xd7(1:1), 1, ilinx, 1.0e-3_dp, ier)
      call w_i32(u, row_id, 'splinck_db', 'n1', 'ilinx', ilinx)
      call w_i32(u, row_id, 'splinck_db', 'n1', 'ier', ier)
      call splinck_db(xd_tol, 5, ilinx, 1.0e-3_dp, ier)
      call w_i32(u, row_id, 'splinck_db', 'tol_unif', 'ilinx', ilinx)
      call w_i32(u, row_id, 'splinck_db', 'tol_unif', 'ier', ier)
      call splinck_db(xd_tol, 5, ilinx, 1.0e-4_dp, ier)
      call w_i32(u, row_id, 'splinck_db', 'tol_nu', 'ilinx', ilinx)
      call splinck_db(xd_bad, 4, ilinx, 1.0e-3_dp, ier)
      call w_i32(u, row_id, 'splinck_db', 'bad_dup', 'ier', ier)

      xs7 = real(xd7)
      xs_tol = real(xd_tol)
      xs_bad = real(xd_bad)
      call splinck(xs7(1:1), 1, ilinx, 1.0e-3, ier)
      call w_i32(u, row_id, 'splinck_sg', 'n1', 'ilinx', ilinx)
      call splinck(xs_tol, 5, ilinx, 1.0e-3, ier)
      call w_i32(u, row_id, 'splinck_sg', 'tol_unif', 'ilinx', ilinx)
      call splinck(xs_tol, 5, ilinx, 1.0e-4, ier)
      call w_i32(u, row_id, 'splinck_sg', 'tol_nu', 'ilinx', ilinx)
      call splinck(xs_bad, 4, ilinx, 1.0e-3, ier)
      call w_i32(u, row_id, 'splinck_sg', 'bad_dup', 'ier', ier)

      ! 3. zonfind_db / zonfind covering all branches including #1408 fallthrough
      idx = -5
      call zonfind_db(xd7, 7, 1.5_dp, idx)
      call w_i32(u, row_id, 'zonfind_db', 'oob_hint', 'idx', idx)
      idx = 5
      call zonfind_db(xd7, 7, 1.5_dp, idx)
      call w_i32(u, row_id, 'zonfind_db', 'step_left', 'idx', idx)
      idx = 5
      call zonfind_db(xd7, 7, 0.0_dp, idx)
      call w_i32(u, row_id, 'zonfind_db', 'bisect_left', 'idx', idx)
      idx = 6
      call zonfind_db(xd7, 7, 0.0_dp, idx)
      call w_i32(u, row_id, 'zonfind_db', 'left_to_1', 'idx', idx)
      idx = 2
      call zonfind_db(xd7, 7, 1.5_dp, idx)
      call w_i32(u, row_id, 'zonfind_db', 'step_right', 'idx', idx)
      idx = 1
      call zonfind_db(xd7, 7, 3.5_dp, idx)
      call w_i32(u, row_id, 'zonfind_db', 'bisect_right', 'idx', idx)
      idx = 4
      call zonfind_db(xd7, 7, 5.0_dp, idx)
      call w_i32(u, row_id, 'zonfind_db', 'bisect_right_hi', 'idx', idx)
      idx = 5
      call zonfind_db(xd7, 7, 4.5_dp, idx)
      call w_i32(u, row_id, 'zonfind_db', 'fallthrough_1408', 'idx', idx)
      idx = 3
      call zonfind_db(xd7, 7, 0.7_dp, idx)
      call w_i32(u, row_id, 'zonfind_db', 'in_cell', 'idx', idx)

      idx = -5
      call zonfind(xs7, 7, 1.5, idx)
      call w_i32(u, row_id, 'zonfind_sg', 'oob_hint', 'idx', idx)
      idx = 5
      call zonfind(xs7, 7, 1.5, idx)
      call w_i32(u, row_id, 'zonfind_sg', 'step_left', 'idx', idx)
      idx = 5
      call zonfind(xs7, 7, 0.0, idx)
      call w_i32(u, row_id, 'zonfind_sg', 'bisect_left', 'idx', idx)
      idx = 1
      call zonfind(xs7, 7, 3.5, idx)
      call w_i32(u, row_id, 'zonfind_sg', 'bisect_right', 'idx', idx)
      idx = 4
      call zonfind(xs7, 7, 5.0, idx)
      call w_i32(u, row_id, 'zonfind_sg', 'bisect_right_hi', 'idx', idx)
      idx = 5
      call zonfind(xs7, 7, 4.5, idx)
      call w_i32(u, row_id, 'zonfind_sg', 'fallthrough_1408', 'idx', idx)

      ! 4. mkspline_db / cspline_db / V_SPLINE_db / interp_mkspline_db and _sg twins
      bc_pairs = reshape([ &
         -1, -1, &
          0,  0, &
          1,  2, &
          3,  4, &
          5,  6, &
          7,  0, &
          2,  1, &
          4,  3, &
          6,  7 ], [2, 9])

      do k = 1, 9
         ibc1 = bc_pairs(1, k)
         ibc2 = bc_pairs(2, k)
         fspl2 = 0.0_dp
         fspl2(1, :) = sin(xd7) + 0.1_dp * xd7**2
         if (ibc1 == -1) fspl2(1, 7) = fspl2(1, 1)
         call interp_mkspline_db(xd7, 7, fspl2, ibc1, 0.75_dp, ibc2, -0.45_dp, ilinx, ier)
         write(lbl, '(A,I0,A,I0)') 'bc_', ibc1, '_', ibc2
         call w_i32(u, row_id, 'mkspline_db', trim(lbl), 'ilinx', ilinx)
         call w_i32(u, row_id, 'mkspline_db', trim(lbl), 'ier', ier)
         do idx = 1, 7
            write(lbl, '(A,I0,A,I0,A,I0)') 'bc_', ibc1, '_', ibc2, '_p', idx
            call w_dp(u, row_id, 'mkspline_db', trim(lbl), 'f2', fspl2(2, idx))
         end do

         fspl4 = 0.0_dp
         fspl4(1, :) = sin(xd7) + 0.1_dp * xd7**2
         if (ibc1 == -1) fspl4(1, 7) = fspl4(1, 1)
         if (ibc1 == 1) fspl4(2, 1) = 0.75_dp
         if (ibc1 == 2) fspl4(3, 1) = 0.75_dp
         if (ibc2 == 1) fspl4(2, 7) = -0.45_dp
         if (ibc2 == 2) fspl4(3, 7) = -0.45_dp
         call v_spline_db(ibc1, ibc2, 7, xd7, fspl4, wk)
         do idx = 1, 7
            write(lbl, '(A,I0,A,I0,A,I0)') 'bc_', ibc1, '_', ibc2, '_p', idx
            call w_dp(u, row_id, 'v_spline_db', trim(lbl), 'c2', fspl4(2, idx))
            call w_dp(u, row_id, 'v_spline_db', trim(lbl), 'c3', fspl4(3, idx))
            call w_dp(u, row_id, 'v_spline_db', trim(lbl), 'c4', fspl4(4, idx))
         end do

         ! _sg
         fspl2_s = 0.0
         do idx = 1, 7
            fspl2_s(1, idx) = real(sin(xd7(idx)) + 0.1_dp * xd7(idx)**2)
         end do
         if (ibc1 == -1) fspl2_s(1, 7) = fspl2_s(1, 1)
         call mkspline(xs7, 7, fspl2_s, ibc1, 0.75, ibc2, -0.45, ilinx, ier)
         write(lbl, '(A,I0,A,I0)') 'bc_', ibc1, '_', ibc2
         call w_i32(u, row_id, 'mkspline_sg', trim(lbl), 'ier', ier)
         do idx = 1, 7
            write(lbl, '(A,I0,A,I0,A,I0)') 'bc_', ibc1, '_', ibc2, '_p', idx
            call w_sp(u, row_id, 'mkspline_sg', trim(lbl), 'f2', fspl2_s(2, idx))
         end do

         fspl4_s = 0.0
         do idx = 1, 7
            fspl4_s(1, idx) = real(sin(xd7(idx)) + 0.1_dp * xd7(idx)**2)
         end do
         if (ibc1 == -1) fspl4_s(1, 7) = fspl4_s(1, 1)
         if (ibc1 == 1) fspl4_s(2, 1) = 0.75
         if (ibc1 == 2) fspl4_s(3, 1) = 0.75
         if (ibc2 == 1) fspl4_s(2, 7) = -0.45
         if (ibc2 == 2) fspl4_s(3, 7) = -0.45
         call v_spline(ibc1, ibc2, 7, xs7, fspl4_s, wk_s)
         do idx = 1, 7
            write(lbl, '(A,I0,A,I0,A,I0)') 'bc_', ibc1, '_', ibc2, '_p', idx
            call w_sp(u, row_id, 'v_spline_sg', trim(lbl), 'c2', fspl4_s(2, idx))
            call w_sp(u, row_id, 'v_spline_sg', trim(lbl), 'c3', fspl4_s(3, idx))
            call w_sp(u, row_id, 'v_spline_sg', trim(lbl), 'c4', fspl4_s(4, idx))
         end do
      end do

      ! n=2 and n=3 cases for V_SPLINE / cspline / mkspline (exercises n==2, n==3 branches)
      xd2 = [0.0_dp, 1.5_dp]
      xd3 = [0.0_dp, 0.4_dp, 1.5_dp]
      fspl4(:, 1:2) = 0.0_dp
      fspl4(1, 1:2) = [1.0_dp, 4.0_dp]
      call cspline_db(xd2, 2, fspl4(:, 1:2), 0, 0.0_dp, 0, 0.0_dp, wk, 20, ilinx, ier)
      call w_i32(u, row_id, 'cspline_db', 'n2_nak', 'ier', ier)
      call w_dp(u, row_id, 'cspline_db', 'n2_nak', 'c2_1', fspl4(2, 1))
      call w_dp(u, row_id, 'cspline_db', 'n2_nak', 'c2_2', fspl4(2, 2))

      fspl4(:, 1:3) = 0.0_dp
      fspl4(1, 1:3) = [1.0_dp, 2.2_dp, 5.0_dp]
      call cspline_db(xd3, 3, fspl4(:, 1:3), 7, 0.0_dp, 6, 0.0_dp, wk, 20, ilinx, ier)
      call w_i32(u, row_id, 'cspline_db', 'n3_76', 'ier', ier)
      call w_dp(u, row_id, 'cspline_db', 'n3_76', 'c3_1', fspl4(3, 1))
      call w_dp(u, row_id, 'cspline_db', 'n3_76', 'c4_2', fspl4(4, 2))

      ! cspline error paths (iwk too small, bad ibc, bad x)
      call cspline_db(xd7, 7, fspl4, 0, 0.0_dp, 0, 0.0_dp, wk, 5, ilinx, ier)
      call w_i32(u, row_id, 'cspline_db', 'err_wk', 'ier', ier)
      call cspline_db(xd_bad, 4, fspl4(:, 1:4), 0, 0.0_dp, 0, 0.0_dp, wk, 20, ilinx, ier)
      call w_i32(u, row_id, 'cspline_db', 'err_x', 'ier', ier)
      call cspline_db(xd7, 7, fspl4, -2, 0.0_dp, 0, 0.0_dp, wk, 20, ilinx, ier)
      call w_i32(u, row_id, 'cspline_db', 'err_bc', 'ier', ier)

      ! _sg n=2, n=3 and errors
      xs2 = real(xd2); xs3 = real(xd3)
      fspl4_s(:, 1:2) = 0.0; fspl4_s(1, 1:2) = [1.0, 4.0]
      call cspline(xs2, 2, fspl4_s(:, 1:2), 0, 0.0, 0, 0.0, wk_s, 20, ilinx, ier)
      call w_i32(u, row_id, 'cspline_sg', 'n2_nak', 'ier', ier)
      call w_sp(u, row_id, 'cspline_sg', 'n2_nak', 'c2_1', fspl4_s(2, 1))

      fspl4_s(:, 1:3) = 0.0; fspl4_s(1, 1:3) = [1.0, 2.2, 5.0]
      call cspline(xs3, 3, fspl4_s(:, 1:3), 7, 0.0, 6, 0.0, wk_s, 20, ilinx, ier)
      call w_sp(u, row_id, 'cspline_sg', 'n3_76', 'c3_1', fspl4_s(3, 1))

      call cspline(xs7, 7, fspl4_s, 0, 0.0, 0, 0.0, wk_s, 5, ilinx, ier)
      call w_i32(u, row_id, 'cspline_sg', 'err_wk', 'ier', ier)
      call mkspline(xs_bad, 4, fspl2_s(:, 1:4), 0, 0.0, 0, 0.0, ilinx, ier)
      call w_i32(u, row_id, 'mkspline_sg', 'err_x', 'ier', ier)
      call mkspline_db(xd_bad, 4, fspl2(:, 1:4), 0, 0.0_dp, 0, 0.0_dp, ilinx, ier)
      call w_i32(u, row_id, 'mkspline_db', 'err_x', 'ier', ier)
   end subroutine emit_bicub_1d_and_utils

   subroutine emit_bicub_2d_db(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id

      integer, parameter :: nx = 6, ny = 7
      real(dp), target :: xu(nx), yu(ny), xnu(nx), ynu(ny)
      real(dp), target :: f1(4*nx*ny), f1_per(4*nx*ny), f1_err(4*nx*ny)
      real(dp), pointer :: px(:), py(:), pf1(:), pbcx1(:), pbcx2(:), pbcy1(:), pbcy2(:)
      real(dp), target :: bcx1(ny), bcx2(ny), bcy1(nx), bcy2(nx)
      real(dp) :: bc44(4, 4, nx, ny), wk_bc(4*nx*ny + 5*max(nx, ny))
      real(dp) :: fval(6), fv_vec(4, 6), dxv(3), dyv(3)
      real(dp) :: xp(3), yp(3), hx(3), hxi(3), hy(3), hyi(3)
      real(dp) :: x_get, y_get, dx, dy
      integer :: iv(3), jv(3), ict(6), ict4(4), ilinx, iliny, ilx2, ily2, ier, i, j, k, m
      character(len=40) :: lbl
      integer :: ict_modes(6, 7)

      do i = 1, nx
         xu(i) = -1.0_dp + 0.5_dp * dble(i - 1)
      end do
      do j = 1, ny
         yu(j) = 0.0_dp + 0.4_dp * dble(j - 1)
      end do
      xnu = [-1.0_dp, -0.4_dp, 0.1_dp, 0.8_dp, 1.9_dp, 3.5_dp]
      ynu = [0.0_dp, 0.3_dp, 0.9_dp, 1.8_dp, 3.1_dp, 4.7_dp, 7.0_dp]

      ! 1. bcspline_db with explicit non-zero BCs (iflg2 = 1) + bcspeval_db + bcspevxy_db + bcspevfn_db
      bc44 = 0.0_dp
      do j = 1, ny
         bcx1(j) = 0.5_dp * cos(ynu(j))
         bcx2(j) = -0.3_dp * sin(ynu(j))
         do i = 1, nx
            bc44(1, 1, i, j) = sin(xnu(i)) * cos(ynu(j)) + 0.2_dp * xnu(i)**2 + 0.05_dp * ynu(j)**3
         end do
      end do
      do i = 1, nx
         bcy1(i) = 0.4_dp * xnu(i)
         bcy2(i) = -0.2_dp * xnu(i)
      end do
      call bcspline_db(xnu, nx, ynu, ny, bc44, nx, 1, bcx1, 2, bcx2, 1, bcy1, 2, bcy2, &
         wk_bc, size(wk_bc), ilinx, iliny, ier)
      call w_i32(u, row_id, 'bcspline_db', 'iflg2_12', 'ilinx', ilinx)
      call w_i32(u, row_id, 'bcspline_db', 'iflg2_12', 'iliny', iliny)
      call w_i32(u, row_id, 'bcspline_db', 'iflg2_12', 'ier', ier)
      call w_dp(u, row_id, 'bcspline_db', 'iflg2_12', 'c44_22', bc44(4, 4, 2, 2))
      call w_dp(u, row_id, 'bcspline_db', 'iflg2_12', 'c23_45', bc44(2, 3, 4, 5))

      ! bcspline_db error paths
      call bcspline_db(xnu, nx, ynu, ny, bc44, nx, 1, bcx1, 2, bcx2, 1, bcy1, 2, bcy2, &
         wk_bc, 10, ilx2, ily2, ier)
      call w_i32(u, row_id, 'bcspline_db', 'err_wk', 'ier', ier)
      call bcspline_db(xnu(1:3), 3, ynu, ny, bc44, nx, 0, bcx1, 0, bcx2, 0, bcy1, 0, bcy2, &
         wk_bc, size(wk_bc), ilx2, ily2, ier)
      call w_i32(u, row_id, 'bcspline_db', 'err_nx3', 'ier', ier)

      ! bcspeval_db sequential calls (starting from SAVEd i=0, j=0)
      ict = [1, 1, 1, 1, 1, 1]
      call bcspeval_db(0.35_dp, 1.25_dp, ict, fval, xnu, nx, ynu, ny, ilinx, iliny, bc44, nx, ier)
      call w_i32(u, row_id, 'bcspeval_db', 'pt1', 'ier', ier)
      do k = 1, 6
         write(lbl, '(A,I0)') 'pt1_c', k
         call w_dp(u, row_id, 'bcspeval_db', trim(lbl), 'v', fval(k))
      end do
      call bcspeval_db(0.55_dp, 1.50_dp, ict, fval, xnu, nx, ynu, ny, ilinx, iliny, bc44, nx, ier)
      call w_dp(u, row_id, 'bcspeval_db', 'pt2_samecell', 'f', fval(1))
      call w_dp(u, row_id, 'bcspeval_db', 'pt2_samecell', 'd2xy', fval(6))
      call bcspeval_db(2.5_dp, 5.1_dp, ict, fval, xnu, nx, ynu, ny, ilinx, iliny, bc44, nx, ier)
      call w_dp(u, row_id, 'bcspeval_db', 'pt3_jump', 'f', fval(1))
      call bcspeval_db(-0.7_dp, 0.1_dp, ict, fval, xnu, nx, ynu, ny, ilinx, iliny, bc44, nx, ier)
      call w_dp(u, row_id, 'bcspeval_db', 'pt4_back', 'f', fval(1))
      call bcspeval_db(5.0_dp, 0.1_dp, ict, fval, xnu, nx, ynu, ny, ilinx, iliny, bc44, nx, ier)
      call w_i32(u, row_id, 'bcspeval_db', 'pt5_oob', 'ier', ier)

      ! bcspevxy_db direct (uniform + non-uniform + clamp + oob)
      i = 0; j = 0
      call bcspevxy_db(xu(1) - 1.0e-7_dp, yu(ny) + 1.0e-7_dp, xu, nx, yu, ny, 1, 1, i, j, dx, dy, ier)
      call w_i32(u, row_id, 'bcspevxy_db', 'unif_clamp', 'i', i)
      call w_i32(u, row_id, 'bcspevxy_db', 'unif_clamp', 'j', j)
      call w_dp(u, row_id, 'bcspevxy_db', 'unif_clamp', 'dx', dx)
      call w_dp(u, row_id, 'bcspevxy_db', 'unif_clamp', 'dy', dy)
      call w_i32(u, row_id, 'bcspevxy_db', 'unif_clamp', 'ier', ier)

      i = 3; j = 4
      call bcspevxy_db(1.2_dp, 2.3_dp, xnu, nx, ynu, ny, 2, 2, i, j, dx, dy, ier)
      call w_i32(u, row_id, 'bcspevxy_db', 'nu_step', 'i', i)
      call w_i32(u, row_id, 'bcspevxy_db', 'nu_step', 'j', j)
      call w_dp(u, row_id, 'bcspevxy_db', 'nu_step', 'dx', dx)
      call w_dp(u, row_id, 'bcspevxy_db', 'nu_step', 'dy', dy)

      ! bcspevfn_db all ict modes (-1, 1/2, 3, 4, 5, 6) vectorized ivec=3, ivd=4
      ict_modes = reshape([ &
         -1, 0, 0, 0, 0, 0, &
          1, 1, 1, 1, 1, 1, &
          0, 1, 0, 1, 0, 1, &
          3, 1, 1, 1, 1, 0, &
          4, 1, 1, 1, 0, 0, &
          5, 1, 1, 0, 0, 0, &
          6, 1, 0, 0, 0, 0 ], [6, 7])
      iv = [1, 3, 5]
      jv = [1, 4, 6]
      dxv = [0.15_dp, 0.45_dp, 0.80_dp]
      dyv = [0.05_dp, 0.35_dp, 1.10_dp]
      do m = 1, 7
         fv_vec = 0.0_dp
         call bcspevfn_db(ict_modes(:, m), 3, 4, fv_vec, iv, jv, dxv, dyv, bc44, nx, ny)
         do k = 1, 6
            do i = 1, 3
               write(lbl, '(A,I0,A,I0,A,I0)') 'm', m, '_v', i, '_c', k
               call w_dp(u, row_id, 'bcspevfn_db', trim(lbl), 'fv', fv_vec(i, k))
            end do
         end do
      end do

      ! 2. do_mkbicub_db + interp_mkbicub_db (non-zero iflg2 + periodic) + fvbicub_db all ict modes
      f1 = 0.0_dp
      do j = 1, ny
         do i = 1, nx
            f1(1 + 4*((i - 1) + nx*(j - 1))) = sin(xnu(i)) * cos(ynu(j)) + 0.2_dp * xnu(i)**2
         end do
      end do
      px => xnu; py => ynu; pf1 => f1
      pbcx1 => bcx1; pbcx2 => bcx2; pbcy1 => bcy1; pbcy2 => bcy2
      call interp_mkbicub_db(px, nx, py, ny, pf1, nx, 1, pbcx1, 2, pbcx2, 1, pbcy1, 2, pbcy2, ilinx, iliny, ier)
      call w_i32(u, row_id, 'mkbicub_db', 'nu_12', 'ilinx', ilinx)
      call w_i32(u, row_id, 'mkbicub_db', 'nu_12', 'iliny', iliny)
      call w_i32(u, row_id, 'mkbicub_db', 'nu_12', 'ier', ier)
      call w_dp(u, row_id, 'mkbicub_db', 'nu_12', 'c4_23', f1(4 + 4*((2 - 1) + nx*(3 - 1))))

      ! Periodic BC (-1) on uniform grid
      f1_per = 0.0_dp
      do j = 1, ny
         do i = 1, nx
            f1_per(1 + 4*((i - 1) + nx*(j - 1))) = cos(xu(i)) + sin(yu(j))
         end do
         f1_per(1 + 4*((nx - 1) + nx*(j - 1))) = f1_per(1 + 4*(0 + nx*(j - 1)))
      end do
      do i = 1, nx
         f1_per(1 + 4*((i - 1) + nx*(ny - 1))) = f1_per(1 + 4*((i - 1) + nx*0))
      end do
      px => xu; py => yu; pf1 => f1_per
      call do_mkbicub_db(px, nx, py, ny, pf1, nx, -1, pbcx1, 0, pbcx2, -1, pbcy1, 0, pbcy2, ilx2, ily2, ier)
      call w_i32(u, row_id, 'mkbicub_db', 'unif_per', 'ilinx', ilx2)
      call w_i32(u, row_id, 'mkbicub_db', 'unif_per', 'ier', ier)
      call w_dp(u, row_id, 'mkbicub_db', 'unif_per', 'c2_11', f1_per(2))
      call w_dp(u, row_id, 'mkbicub_db', 'unif_per', 'c4_34', f1_per(4 + 4*((3 - 1) + nx*(4 - 1))))

      ! mkbicub_db error paths
      f1_err = 0.0_dp
      pf1 => f1_err
      call do_mkbicub_db(px, nx, py, ny, pf1, nx, -2, pbcx1, 0, pbcx2, 0, pbcy1, 0, pbcy2, ilinx, iliny, ier)
      call w_i32(u, row_id, 'mkbicub_db', 'err_bc', 'ier', ier)

      ! fvbicub_db all 7 ict modes (vectorized ivec=3, ivecd=4)
      pf1 => f1
      xp = [0.2_dp, 0.5_dp, 0.85_dp]
      yp = [0.1_dp, 0.6_dp, 0.9_dp]
      hx = [xnu(2) - xnu(1), xnu(4) - xnu(3), xnu(6) - xnu(5)]
      hxi = 1.0_dp / hx
      hy = [ynu(2) - ynu(1), ynu(5) - ynu(4), ynu(7) - ynu(6)]
      hyi = 1.0_dp / hy
      do m = 1, 7
         fv_vec = 0.0_dp
         call fvbicub_db(ict_modes(:, m), 3, 4, fv_vec, iv, jv, xp, yp, hx, hxi, hy, hyi, pf1, nx, ny)
         do k = 1, 6
            do i = 1, 3
               write(lbl, '(A,I0,A,I0,A,I0)') 'm', m, '_v', i, '_c', k
               call w_dp(u, row_id, 'fvbicub_db', trim(lbl), 'fv', fv_vec(i, k))
            end do
         end do
      end do

      ! 3. herm2xy_db, herm2fcn_db, herm2fcn_mesa_db, evbicub_db, herm2ev_db, interp_evbicub_db
      ! Uniform grid (ilinx=1, iliny=1) safe for evbicub_db, herm2ev_db, interp_evbicub_db at ANY point
      pf1 => f1_per
      ict = [1, 1, 1, 1, 1, 1]
      call interp_evbicub_db(0.25_dp, 1.35_dp, xu, nx, yu, ny, ilx2, ily2, pf1, nx, ict, fval, ier)
      call w_i32(u, row_id, 'interp_evbicub_db', 'unif_mid', 'ier', ier)
      do k = 1, 6
         write(lbl, '(A,I0)') 'unif_mid_c', k
         call w_dp(u, row_id, 'interp_evbicub_db', trim(lbl), 'v', fval(k))
      end do
      call evbicub_db(0.25_dp, 1.35_dp, xu, nx, yu, ny, ilx2, ily2, pf1, nx, ict, fval, ier)
      call w_dp(u, row_id, 'evbicub_db', 'unif_mid', 'f', fval(1))
      call w_dp(u, row_id, 'evbicub_db', 'unif_mid', 'd2xy', fval(6))
      call evbicub_db(xu(nx) + 1.0_dp, 1.0_dp, xu, nx, yu, ny, ilx2, ily2, pf1, nx, ict, fval, ier)
      call w_i32(u, row_id, 'evbicub_db', 'oob', 'ier', ier)

      ! Non-uniform off-knot point (hint_matters == false)
      pf1 => f1
      call interp_evbicub_db(0.45_dp, 1.35_dp, xnu, nx, ynu, ny, 2, 2, pf1, nx, ict, fval, ier)
      call w_dp(u, row_id, 'interp_evbicub_db', 'nu_offknot', 'f', fval(1))
      call w_dp(u, row_id, 'interp_evbicub_db', 'nu_offknot', 'd2x', fval(4))

      ! herm2ev_db on uniform & off-knot non-uniform (4 output channels: f, dfdx, dfdy, d2fdxdy)
      ict4 = [1, 1, 1, 1]
      fval = 0.0_dp
      call herm2ev_db(0.25_dp, 1.35_dp, xu, nx, yu, ny, 1, 1, f1_per, nx, ict4, fval(1:4), ier)
      call w_i32(u, row_id, 'herm2ev_db', 'unif_mid', 'ier', ier)
      do k = 1, 4
         write(lbl, '(A,I0)') 'unif_mid_c', k
         call w_dp(u, row_id, 'herm2ev_db', trim(lbl), 'v', fval(k))
      end do
      call herm2ev_db(0.45_dp, 1.35_dp, xnu, nx, ynu, ny, 2, 2, f1, nx, ict4, fval(1:4), ier)
      call w_dp(u, row_id, 'herm2ev_db', 'nu_offknot', 'f', fval(1))
      call w_dp(u, row_id, 'herm2ev_db', 'nu_offknot', 'd2xy', fval(4))

      ! herm2fcn_db and herm2fcn_mesa_db across selective ict4 bitmasks (vectorized ivec=3, ivecd=4)
      do m = 1, 4
         if (m == 1) ict4 = [1, 1, 1, 1]
         if (m == 2) ict4 = [1, 0, 1, 0]
         if (m == 3) ict4 = [0, 1, 0, 1]
         if (m == 4) ict4 = [0, 0, 0, 1]
         fv_vec = 0.0_dp
         call herm2fcn_db(ict4, 3, 4, fv_vec(:, 1:4), iv, jv, xp, yp, hx, hxi, hy, hyi, f1, nx, ny)
         do k = 1, 4
            do i = 1, 3
               write(lbl, '(A,I0,A,I0,A,I0)') 'm', m, '_v', i, '_c', k
               call w_dp(u, row_id, 'herm2fcn_db', trim(lbl), 'fv', fv_vec(i, k))
            end do
         end do
         fv_vec = 0.0_dp
         call herm2fcn_mesa_db(ict4, 3, 4, fv_vec(:, 1:4), iv, jv, xp, yp, hx, hxi, hy, hyi, pf1, nx, ny)
         do k = 1, 4
            do i = 1, 3
               write(lbl, '(A,I0,A,I0,A,I0)') 'm', m, '_v', i, '_c', k
               call w_dp(u, row_id, 'herm2fcn_mesa_db', trim(lbl), 'fv', fv_vec(i, k))
            end do
         end do
      end do

      ! herm2xy_db direct with explicit hints + y-OOB (L2111) and lower-y clamp
      i = 4; j = 5
      call herm2xy_db(xnu(3), ynu(4), xnu, nx, ynu, ny, 2, 2, i, j, x_get, y_get, hx(1), hxi(1), hy(1), hyi(1), ier)
      call w_i32(u, row_id, 'herm2xy_db', 'knot_hint45', 'i', i)
      call w_i32(u, row_id, 'herm2xy_db', 'knot_hint45', 'j', j)
      call w_dp(u, row_id, 'herm2xy_db', 'knot_hint45', 'xp', x_get)
      call w_dp(u, row_id, 'herm2xy_db', 'knot_hint45', 'hxi', hxi(1))
      i = 1; j = 1
      call herm2xy_db(xnu(2), ynu(ny) + 1.0_dp, xnu, nx, ynu, ny, 2, 2, i, j, x_get, y_get, hx(1), hxi(1), hy(1), hyi(1), ier)
      call w_i32(u, row_id, 'herm2xy_db', 'oob_y_hi', 'ier', ier)
      i = 1; j = 1
      call herm2xy_db(xnu(2), ynu(1) - 1.0e-7_dp, xnu, nx, ynu, ny, 2, 2, i, j, x_get, y_get, hx(1), hxi(1), hy(1), hyi(1), ier)
      call w_i32(u, row_id, 'herm2xy_db', 'clamp_y_lo', 'ier', ier)
      call w_dp(u, row_id, 'herm2xy_db', 'clamp_y_lo', 'yp', y_get)
   end subroutine emit_bicub_2d_db

   subroutine emit_bicub_2d_sg(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id

      integer, parameter :: nx = 6, ny = 7
      real, target :: xu(nx), yu(ny), xnu(nx), ynu(ny)
      real, target :: f1(4*nx*ny), f1_per(4*nx*ny)
      real, pointer :: px(:), py(:), pf1(:)
      real :: bcx1(ny), bcx2(ny), bcy1(nx), bcy2(nx)
      real :: bc44(4, 4, nx, ny), fval(6), fv_vec(4, 6), dxv(3), dyv(3)
      real :: xp(3), yp(3), hx(3), hxi(3), hy(3), hyi(3)
      real :: x_get, y_get, dx, dy
      integer :: iv(3), jv(3), ict(6), ict4(4), ilinx, iliny, ilx2, ily2, ier, i, j, k, m
      character(len=40) :: lbl
      integer :: ict_modes(6, 7)

      do i = 1, nx
         xu(i) = -1.0 + 0.5 * real(i - 1)
      end do
      do j = 1, ny
         yu(j) = 0.0 + 0.4 * real(j - 1)
      end do
      xnu = [-1.0, -0.4, 0.1, 0.8, 1.9, 3.5]
      ynu = [0.0, 0.3, 0.9, 1.8, 3.1, 4.7, 7.0]

      do j = 1, ny
         bcx1(j) = real(0.5_dp * cos(dble(ynu(j))))
         bcx2(j) = real(-0.3_dp * sin(dble(ynu(j))))
      end do
      bcy1 = [(0.4 * xnu(i), i = 1, nx)]
      bcy2 = [(-0.2 * xnu(i), i = 1, nx)]

      f1 = 0.0
      do j = 1, ny
         do i = 1, nx
            f1(1 + 4*((i - 1) + nx*(j - 1))) = real(sin(dble(xnu(i))) * cos(dble(ynu(j))) + 0.2_dp * dble(xnu(i))**2)
         end do
      end do
      px => xnu; py => ynu; pf1 => f1
      call interp_mkbicub_sg(px, nx, py, ny, pf1, nx, 1, bcx1, 2, bcx2, 1, bcy1, 2, bcy2, ilinx, iliny, ier)
      call w_i32(u, row_id, 'mkbicub_sg', 'nu_12', 'ilinx', ilinx)
      call w_i32(u, row_id, 'mkbicub_sg', 'nu_12', 'iliny', iliny)
      call w_i32(u, row_id, 'mkbicub_sg', 'nu_12', 'ier', ier)
      call w_sp(u, row_id, 'mkbicub_sg', 'nu_12', 'c4_23', f1(4 + 4*((2 - 1) + nx*(3 - 1))))

      f1_per = 0.0
      do j = 1, ny
         do i = 1, nx
            f1_per(1 + 4*((i - 1) + nx*(j - 1))) = real(cos(dble(xu(i))) + sin(dble(yu(j))))
         end do
         f1_per(1 + 4*((nx - 1) + nx*(j - 1))) = f1_per(1 + 4*(0 + nx*(j - 1)))
      end do
      do i = 1, nx
         f1_per(1 + 4*((i - 1) + nx*(ny - 1))) = f1_per(1 + 4*((i - 1) + nx*0))
      end do
      pf1 => f1_per
      call do_mkbicub(xu, nx, yu, ny, pf1, nx, -1, bcx1, 0, bcx2, -1, bcy1, 0, bcy2, ilx2, ily2, ier)
      call w_i32(u, row_id, 'mkbicub_sg', 'unif_per', 'ier', ier)
      call w_sp(u, row_id, 'mkbicub_sg', 'unif_per', 'c2_11', f1_per(2))

      ! bcspevxy / bcspevfn (_sg)
      i = 0; j = 0
      call bcspevxy(xu(1) - 1.0e-7, yu(ny) + 1.0e-7, xu, nx, yu, ny, 1, 1, i, j, dx, dy, ier)
      call w_i32(u, row_id, 'bcspevxy_sg', 'unif_clamp', 'i', i)
      call w_i32(u, row_id, 'bcspevxy_sg', 'unif_clamp', 'j', j)
      call w_sp(u, row_id, 'bcspevxy_sg', 'unif_clamp', 'dx', dx)
      i = 4; j = 5
      call bcspevxy(0.5, 2.2, xnu, nx, ynu, ny, 2, 2, i, j, dx, dy, ier)
      call w_i32(u, row_id, 'bcspevxy_sg', 'nu_step', 'i', i)
      call w_sp(u, row_id, 'bcspevxy_sg', 'nu_step', 'dy', dy)

      ! Deterministic 4x4 Taylor coeff array for bcspevfn
      do j = 1, ny
         do i = 1, nx
            do k = 1, 4
               do m = 1, 4
                  bc44(m, k, i, j) = 0.1 * real(m + 2*k) + 0.02 * real(i - j)
               end do
            end do
         end do
      end do
      ict_modes = reshape([ &
         -1, 0, 0, 0, 0, 0, &
          1, 1, 1, 1, 1, 1, &
          0, 1, 0, 1, 0, 1, &
          3, 1, 1, 1, 1, 0, &
          4, 1, 1, 1, 0, 0, &
          5, 1, 1, 0, 0, 0, &
          6, 1, 0, 0, 0, 0 ], [6, 7])
      iv = [1, 3, 5]
      jv = [1, 4, 6]
      dxv = [0.15, 0.45, 0.80]
      dyv = [0.05, 0.35, 1.10]
      do m = 1, 7
         fv_vec = 0.0
         call bcspevfn(ict_modes(:, m), 3, 4, fv_vec, iv, jv, dxv, dyv, bc44, nx, ny)
         do k = 1, 6
            do i = 1, 3
               write(lbl, '(A,I0,A,I0,A,I0)') 'm', m, '_v', i, '_c', k
               call w_sp(u, row_id, 'bcspevfn_sg', trim(lbl), 'fv', fv_vec(i, k))
            end do
         end do
      end do

      ! fvbicub (_sg, #1406 integer z36th=0)
      pf1 => f1
      xp = [0.2, 0.5, 0.85]
      yp = [0.1, 0.6, 0.9]
      hx = [xnu(2) - xnu(1), xnu(4) - xnu(3), xnu(6) - xnu(5)]
      hxi = 1.0 / hx
      hy = [ynu(2) - ynu(1), ynu(5) - ynu(4), ynu(7) - ynu(6)]
      hyi = 1.0 / hy
      do m = 1, 7
         fv_vec = 0.0
         call fvbicub(ict_modes(:, m), 3, 4, fv_vec, iv, jv, xp, yp, hx, hxi, hy, hyi, pf1, nx, ny)
         do k = 1, 6
            do i = 1, 3
               write(lbl, '(A,I0,A,I0,A,I0)') 'm', m, '_v', i, '_c', k
               call w_sp(u, row_id, 'fvbicub_sg', trim(lbl), 'fv', fv_vec(i, k))
            end do
         end do
      end do

      ! herm2fcn (_sg)
      do m = 1, 3
         if (m == 1) ict4 = [1, 1, 1, 1]
         if (m == 2) ict4 = [1, 0, 1, 0]
         if (m == 3) ict4 = [0, 1, 0, 1]
         fv_vec = 0.0
         call herm2fcn(ict4, 3, 4, fv_vec(:, 1:4), iv, jv, xp, yp, hx, hxi, hy, hyi, f1, nx, ny)
         do k = 1, 4
            do i = 1, 3
               write(lbl, '(A,I0,A,I0,A,I0)') 'm', m, '_v', i, '_c', k
               call w_sp(u, row_id, 'herm2fcn_sg', trim(lbl), 'fv', fv_vec(i, k))
            end do
         end do
      end do

      ! evbicub, interp_evbicub_sg, herm2xy
      pf1 => f1_per
      ict = [1, 1, 1, 1, 1, 1]
      call interp_evbicub_sg(0.25, 1.35, xu, nx, yu, ny, ilx2, ily2, pf1, nx, ict, fval, ier)
      call w_i32(u, row_id, 'interp_evbicub_sg', 'unif_mid', 'ier', ier)
      do k = 1, 6
         write(lbl, '(A,I0)') 'unif_mid_c', k
         call w_sp(u, row_id, 'interp_evbicub_sg', trim(lbl), 'v', fval(k))
      end do
      call evbicub(0.25, 1.35, xu, nx, yu, ny, ilx2, ily2, pf1, nx, ict, fval, ier)
      call w_sp(u, row_id, 'evbicub_sg', 'unif_mid', 'f', fval(1))
      call w_sp(u, row_id, 'evbicub_sg', 'unif_mid', 'd2xy', fval(6))

      pf1 => f1
      call interp_evbicub_sg(0.45, 1.35, xnu, nx, ynu, ny, 2, 2, pf1, nx, ict, fval, ier)
      call w_sp(u, row_id, 'interp_evbicub_sg', 'nu_offknot', 'f', fval(1))

      i = 4; j = 5
      call herm2xy(xnu(3), ynu(4), xnu, nx, ynu, ny, 2, 2, i, j, x_get, y_get, hx(1), hxi(1), hy(1), hyi(1), ier)
      call w_i32(u, row_id, 'herm2xy_sg', 'knot_hint45', 'i', i)
      call w_i32(u, row_id, 'herm2xy_sg', 'knot_hint45', 'j', j)
      call w_sp(u, row_id, 'herm2xy_sg', 'knot_hint45', 'xp', x_get)
      i = 1; j = 1
      call herm2xy(xnu(2), ynu(ny) + 1.0, xnu, nx, ynu, ny, 2, 2, i, j, x_get, y_get, hx(1), hxi(1), hy(1), hyi(1), ier)
      call w_i32(u, row_id, 'herm2xy_sg', 'oob_y_hi', 'ier', ier)
   end subroutine emit_bicub_2d_sg

   subroutine emit_bipm(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id

      integer, parameter :: nx = 5, ny = 6, nf2 = 7
      real(dp), target :: x(nx), y(ny), f1(4*nf2*ny), x_bad(nx)
      real(dp), pointer :: px(:), py(:), pf1(:)
      real(dp) :: z
      real, target :: xs(nx), ys(ny), f1s(4*nf2*ny), xs_bad(nx)
      real, pointer :: pxs(:), pys(:), pf1s(:)
      real :: zs
      integer :: i, j, ier
      real(dp) :: qpts(2, 6)
      character(len=32) :: lbl

      x = [-1.0_dp, -0.2_dp, 0.5_dp, 1.4_dp, 3.0_dp]
      y = [10.0_dp, 15.0_dp, 22.0_dp, 35.0_dp, 50.0_dp, 80.0_dp]
      f1 = 0.0_dp
      do j = 1, ny
         do i = 1, nx
            f1(1 + 4*((i - 1) + nf2*(j - 1))) = exp(-0.3_dp*x(i)) * sin(0.05_dp*y(j)) + 0.1_dp*x(i)**2
         end do
      end do
      px => x; py => y; pf1 => f1
      call interp_mkbipm_db(px, nx, py, ny, pf1, nf2, ier)
      call w_i32(u, row_id, 'bipm_db', 'mk', 'ier', ier)

      qpts = reshape([ &
         -1.0_dp, 10.0_dp, &
          0.1_dp, 12.0_dp, &
          0.5_dp, 25.0_dp, &
          2.1_dp, 42.0_dp, &
          2.9_dp, 65.0_dp, &
          3.0_dp, 20.0_dp ], [2, 6])
      do i = 1, 6
         z = -999.0_dp
         if (mod(i, 2) == 1) then
            call interp_evbipm_db(qpts(1, i), qpts(2, i), px, nx, py, ny, pf1, nf2, z, ier)
         else
            call do_evbipm_db(qpts(1, i), qpts(2, i), px, nx, py, ny, pf1, nf2, z, ier)
         end if
         write(lbl, '(A,I0)') 'q', i
         call w_i32(u, row_id, 'bipm_db', trim(lbl), 'ier', ier)
         if (ier == 0) call w_dp(u, row_id, 'bipm_db', trim(lbl), 'z', z)
      end do
      x_bad = x; x_bad(3) = x_bad(2)
      px => x_bad
      call do_mkbipm_db(px, nx, py, ny, pf1, nf2, ier)
      call w_i32(u, row_id, 'bipm_db', 'err_dup', 'ier', ier)

      ! _sg
      xs = real(x); ys = real(y)
      f1s = 0.0
      do j = 1, ny
         do i = 1, nx
            f1s(1 + 4*((i - 1) + nf2*(j - 1))) = real(exp(-0.3_dp*x(i)) * sin(0.05_dp*y(j)) + 0.1_dp*x(i)**2)
         end do
      end do
      pxs => xs; pys => ys; pf1s => f1s
      call interp_mkbipm_sg(pxs, nx, pys, ny, pf1s, nf2, ier)
      call w_i32(u, row_id, 'bipm_sg', 'mk', 'ier', ier)
      do i = 1, 6
         zs = -999.0
         if (mod(i, 2) == 1) then
            call interp_evbipm_sg(real(qpts(1, i)), real(qpts(2, i)), pxs, nx, pys, ny, pf1s, nf2, zs, ier)
         else
            call do_evbipm_sg(real(qpts(1, i)), real(qpts(2, i)), pxs, nx, pys, ny, pf1s, nf2, zs, ier)
         end if
         write(lbl, '(A,I0)') 'q', i
         call w_i32(u, row_id, 'bipm_sg', trim(lbl), 'ier', ier)
         if (ier == 0) call w_sp(u, row_id, 'bipm_sg', trim(lbl), 'z', zs)
      end do
      xs_bad = xs; xs_bad(3) = xs_bad(2)
      pxs => xs_bad
      call do_mkbipm_sg(pxs, nx, pys, ny, pf1s, nf2, ier)
      call w_i32(u, row_id, 'bipm_sg', 'err_dup', 'ier', ier)
   end subroutine emit_bipm

   subroutine emit_akima(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id

      ! Test NXD/NYD = 2, 3, and 5x4; curved vs planar; NIP=60 (>NIPIMX=51); MD=1 and MD=2; error codes
      real(dp) :: xd5(5), yd4(4), zd54(5, 4), wk54(3, 5, 4)
      real(dp) :: xd2(2), yd2(2), zd22(2, 2), wk22(3, 2, 2)
      real(dp) :: xd3(3), yd3(3), zd33(3, 3), wk33(3, 3, 3)
      real(dp) :: xi60(60), yi60(60), zi60(60), xs_o(5), ys_o(4), zs_o(5, 4)
      real(dp) :: x_bad(3), zi1(1)
      integer :: inxi(51), inyi(51)

      real :: xd5_s(5), yd4_s(4), zd54_s(5, 4), wk54_s(3, 5, 4)
      real :: xd2_s(2), yd2_s(2), zd22_s(2, 2), wk22_s(3, 2, 2)
      real :: xd3_s(3), yd3_s(3), zd33_s(3, 3), wk33_s(3, 3, 3)
      real :: xi60_s(60), yi60_s(60), zi60_s(60), xs_o_s(5), ys_o_s(4), zs_o_s(5, 4)
      real :: x_bad_s(3), zi1_s(1)

      integer :: i, j, k, ier
      character(len=32) :: lbl

      xd5 = [-1.0_dp, -0.3_dp, 0.4_dp, 1.3_dp, 2.5_dp]
      yd4 = [0.0_dp, 0.7_dp, 1.9_dp, 3.2_dp]
      do j = 1, 4
         do i = 1, 5
            zd54(i, j) = sin(xd5(i)) * cos(yd4(j)) + 0.25_dp * xd5(i)**2 - 0.1_dp * yd4(j)**2
         end do
      end do
      do k = 1, 60
         ! Sweep outside-low, interior, and outside-high in both axes
         xi60(k) = -1.4_dp + 0.072_dp * dble(k - 1)
         yi60(k) = -0.5_dp + 0.075_dp * dble(k - 1)
      end do
      call interp_rgbi3p_db(1, 5, 4, xd5, yd4, zd54, 60, xi60, yi60, zi60, ier, wk54)
      call w_i32(u, row_id, 'akima_db', 'curved_5x4_p60', 'ier', ier)
      do k = 1, 60, 5
         write(lbl, '(A,I0)') 'p', k
         call w_dp(u, row_id, 'akima_db', trim(lbl), 'zi', zi60(k))
      end do
      call w_dp(u, row_id, 'akima_db', 'p60', 'zi', zi60(60))

      ! MD=2 surface call reusing wk54
      xs_o = [-1.2_dp, -0.3_dp, 0.6_dp, 1.8_dp, 2.8_dp]
      ys_o = [-0.2_dp, 0.9_dp, 2.5_dp, 3.6_dp]
      call interp_rgsf3p_db(2, 5, 4, xd5, yd4, zd54, 5, xs_o, 4, ys_o, zs_o, ier, wk54)
      call w_i32(u, row_id, 'akima_db', 'surf_5x4', 'ier', ier)
      call w_dp(u, row_id, 'akima_db', 'surf_5x4', 'z11', zs_o(1, 1))
      call w_dp(u, row_id, 'akima_db', 'surf_5x4', 'z32', zs_o(3, 2))
      call w_dp(u, row_id, 'akima_db', 'surf_5x4', 'z54', zs_o(5, 4))

      ! Planar surface on 5x4 -> hits volf <= epsln branch in RGPD3P
      do j = 1, 4
         do i = 1, 5
            zd54(i, j) = 2.0_dp + 1.5_dp * xd5(i) - 0.8_dp * yd4(j)
         end do
      end do
      call do_RGBI3P_db(1, 5, 4, xd5, yd4, zd54, 10, xi60(1:10), yi60(1:10), zi60(1:10), ier, wk54)
      call w_dp(u, row_id, 'akima_db', 'planar_5x4', 'z5', zi60(5))

      ! 2x2 and 3x3 grids (direct RGPD3P, RGLCTN, RGPLNL + do_RGSF3P)
      xd2 = [0.0_dp, 1.0_dp]; yd2 = [0.0_dp, 2.0_dp]
      zd22 = reshape([1.0_dp, 2.0_dp, 3.0_dp, 5.0_dp], [2, 2])
      call do_RGBI3P_db(1, 2, 2, xd2, yd2, zd22, 4, [-0.5_dp, 0.4_dp, 1.5_dp, 0.5_dp], &
         [-0.5_dp, 0.9_dp, 2.5_dp, 2.5_dp], zi60(1:4), ier, wk22)
      do k = 1, 4
         write(lbl, '(A,I0)') 'g22_p', k
         call w_dp(u, row_id, 'akima_db', trim(lbl), 'zi', zi60(k))
      end do

      xd3 = [0.0_dp, 0.7_dp, 2.0_dp]; yd3 = [0.0_dp, 1.1_dp, 2.5_dp]
      do j = 1, 3
         do i = 1, 3
            zd33(i, j) = xd3(i)**2 + 0.5_dp * yd3(j)**2 + xd3(i) * yd3(j)
         end do
      end do
      call RGPD3P_db(3, 3, xd3, yd3, zd33, wk33)
      call RGLCTN_db(3, 3, xd3, yd3, 3, [-0.1_dp, 0.5_dp, 2.1_dp], [0.5_dp, 1.1_dp, 2.6_dp], inxi, inyi)
      call RGPLNL_db(3, 3, xd3, yd3, zd33, wk33, 3, [-0.1_dp, 0.5_dp, 2.1_dp], [0.5_dp, 1.1_dp, 2.6_dp], inxi, inyi, zi60(1:3))
      call w_i32(u, row_id, 'akima_db', 'g33_loc', 'ix1', inxi(1))
      call w_i32(u, row_id, 'akima_db', 'g33_loc', 'iy2', inyi(2))
      call w_dp(u, row_id, 'akima_db', 'g33_direct', 'z1', zi60(1))
      call w_dp(u, row_id, 'akima_db', 'g33_direct', 'z2', zi60(2))
      call w_dp(u, row_id, 'akima_db', 'g33_direct', 'z3', zi60(3))

      ! Error paths (ier=1..5/6)
      x_bad = [0.0_dp, 0.0_dp, 1.0_dp]
      call do_RGBI3P_db(1, 1, 3, xd3, yd3, zd33, 1, [0.5_dp], [0.5_dp], zi1, ier, wk33)
      call w_i32(u, row_id, 'akima_db', 'err_nxd', 'ier', ier)
      call do_RGBI3P_db(1, 3, 1, xd3, yd3, zd33, 1, [0.5_dp], [0.5_dp], zi1, ier, wk33)
      call w_i32(u, row_id, 'akima_db', 'err_nyd', 'ier', ier)
      call do_RGBI3P_db(1, 3, 3, x_bad, yd3, zd33, 1, [0.5_dp], [0.5_dp], zi1, ier, wk33)
      call w_i32(u, row_id, 'akima_db', 'err_xd', 'ier', ier)
      call do_RGBI3P_db(1, 3, 3, xd3, x_bad, zd33, 1, [0.5_dp], [0.5_dp], zi1, ier, wk33)
      call w_i32(u, row_id, 'akima_db', 'err_yd', 'ier', ier)
      call do_RGSF3P_db(1, 3, 3, xd3, yd3, zd33, 0, xs_o(1:1), 1, ys_o(1:1), zs_o(1:1, 1:1), ier, wk33)
      call w_i32(u, row_id, 'akima_db', 'err_nxi', 'ier', ier)
      call do_RGSF3P_db(1, 3, 3, xd3, yd3, zd33, 1, xs_o(1:1), 0, ys_o(1:1), zs_o(1:1, 1:1), ier, wk33)
      call w_i32(u, row_id, 'akima_db', 'err_nyi', 'ier', ier)

      ! _sg twin
      xd5_s = real(xd5); yd4_s = real(yd4)
      do j = 1, 4
         do i = 1, 5
            zd54_s(i, j) = real(sin(xd5(i)) * cos(yd4(j)) + 0.25_dp * xd5(i)**2 - 0.1_dp * yd4(j)**2)
         end do
      end do
      xi60_s = real(xi60); yi60_s = real(yi60)
      call interp_RGBI3P_sg(1, 5, 4, xd5_s, yd4_s, zd54_s, 60, xi60_s, yi60_s, zi60_s, ier, wk54_s)
      call w_i32(u, row_id, 'akima_sg', 'curved_5x4_p60', 'ier', ier)
      do k = 1, 60, 5
         write(lbl, '(A,I0)') 'p', k
         call w_sp(u, row_id, 'akima_sg', trim(lbl), 'zi', zi60_s(k))
      end do
      call w_sp(u, row_id, 'akima_sg', 'p60', 'zi', zi60_s(60))

      xs_o_s = real(xs_o); ys_o_s = real(ys_o)
      call interp_RGSF3P_sg(2, 5, 4, xd5_s, yd4_s, zd54_s, 5, xs_o_s, 4, ys_o_s, zs_o_s, ier, wk54_s)
      call w_i32(u, row_id, 'akima_sg', 'surf_5x4', 'ier', ier)
      call w_sp(u, row_id, 'akima_sg', 'surf_5x4', 'z11', zs_o_s(1, 1))
      call w_sp(u, row_id, 'akima_sg', 'surf_5x4', 'z54', zs_o_s(5, 4))

      xd2_s = real(xd2); yd2_s = real(yd2); zd22_s = real(zd22)
      call do_RGBI3P_sg(1, 2, 2, xd2_s, yd2_s, zd22_s, 4, [-0.5, 0.4, 1.5, 0.5], &
         [-0.5, 0.9, 2.5, 2.5], zi60_s(1:4), ier, wk22_s)
      call w_sp(u, row_id, 'akima_sg', 'g22_p2', 'zi', zi60_s(2))

      xd3_s = real(xd3); yd3_s = real(yd3); zd33_s = real(zd33)
      call RGPD3P_sg(3, 3, xd3_s, yd3_s, zd33_s, wk33_s)
      call RGLCTN_sg(3, 3, xd3_s, yd3_s, 3, [-0.1, 0.5, 2.1], [0.5, 1.1, 2.6], inxi, inyi)
      call RGPLNL_sg(3, 3, xd3_s, yd3_s, zd33_s, wk33_s, 3, [-0.1, 0.5, 2.1], [0.5, 1.1, 2.6], inxi, inyi, zi60_s(1:3))
      call w_sp(u, row_id, 'akima_sg', 'g33_direct', 'z2', zi60_s(2))
      call do_RGSF3P_sg(1, 3, 3, xd3_s, yd3_s, zd33_s, 3, [0.1, 0.8, 1.9], 2, [0.2, 1.8], zs_o_s(1:3, 1:2), ier, wk33_s)
      call w_sp(u, row_id, 'akima_sg', 'g33_surf', 'z22', zs_o_s(2, 2))
      x_bad_s = real(x_bad)
      call do_RGBI3P_sg(1, 3, 3, x_bad_s, yd3_s, zd33_s, 1, [0.5], [0.5], zi1_s, ier, wk33_s)
      call w_i32(u, row_id, 'akima_sg', 'err_xd', 'ier', ier)
   end subroutine emit_akima

   subroutine emit_renka(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id

      integer, parameter :: n = 35, nr = 4, n15 = 15
      real(dp) :: x(n), y(n), f(n), rw(n), a(9, n), xmin, ymin, dx, dy, rmax
      real(dp) :: val, c, cx, cy, cxx, cxy, cyy, dsq
      real(dp) :: x15(n15), y15(n15), f15(n15), rw15(n15), a15(9, n15)
      real(dp) :: xcol(n15), ycol(n15), fcol(n15)
      real(dp) :: gv_a, gv_b, gv_c, gv_s, vx(4), vy(4), srow(10)
      integer :: lcell(nr, nr), lnext(n), lcell15(nr, nr), lnext15(n15)

      real :: xs(n), ys(n), fs(n), rws(n), as(9, n), xmins, ymins, dxs, dys, rmaxs
      real :: vals, cs, cxs, cys, cxxs, cxys, cyys, dsqs
      real :: x15s(n15), y15s(n15), f15s(n15), rw15s(n15), a15s(9, n15)
      real :: xcols(n15), ycols(n15), fcols(n15)
      real :: gvs_a, gvs_b, gvs_c, gvs_s, vxs(4), vys(4), srows(10)

      integer :: k, ier, np
      integer(int64) :: seed
      real(dp) :: qx(5), qy(5)
      character(len=32) :: lbl

      ! Deterministic LCG points in [0, 1]^2
      seed = 987654321_int64
      do k = 1, n
         seed = mod(seed * 1103515245_int64 + 12345_int64, 2147483648_int64)
         x(k) = dble(seed) / 2147483648.0_dp
         seed = mod(seed * 1103515245_int64 + 12345_int64, 2147483648_int64)
         y(k) = dble(seed) / 2147483648.0_dp
         f(k) = sin(2.0_dp*x(k)) * cos(3.0_dp*y(k)) + 0.5_dp*x(k)**3 - 0.3_dp*y(k)**2
      end do

      call interp_cshep2_db(n, x, y, f, 17, 20, nr, lcell, lnext, xmin, ymin, dx, dy, rmax, rw, a, ier)
      call w_i32(u, row_id, 'renka_db', 'fit_35', 'ier', ier)
      call w_dp(u, row_id, 'renka_db', 'fit_35', 'rmax', rmax)
      call w_dp(u, row_id, 'renka_db', 'fit_35', 'rw1', rw(1))
      call w_dp(u, row_id, 'renka_db', 'fit_35', 'a5_1', a(5, 1))
      call w_dp(u, row_id, 'renka_db', 'fit_35', 'a9_35', a(9, 35))

      qx = [0.42_dp, 0.77_dp, x(5), 5.0_dp, 0.12_dp]
      qy = [0.63_dp, 0.21_dp, y(5), 5.0_dp, 0.88_dp]
      do k = 1, 5
         write(lbl, '(A,I0)') 'eval_', k
         val = interp_cs2val_db(qx(k), qy(k), n, x, y, f, nr, lcell, lnext, xmin, ymin, dx, dy, rmax, rw, a, ier)
         call w_i32(u, row_id, 'renka_db', trim(lbl), 'val_ier', ier)
         call w_dp(u, row_id, 'renka_db', trim(lbl), 'val', val)
         call interp_cs2grd_db(qx(k), qy(k), n, x, y, f, nr, lcell, lnext, xmin, ymin, dx, dy, rmax, rw, a, c, cx, cy, ier)
         call w_i32(u, row_id, 'renka_db', trim(lbl), 'grd_ier', ier)
         call w_dp(u, row_id, 'renka_db', trim(lbl), 'grd_c', c)
         call w_dp(u, row_id, 'renka_db', trim(lbl), 'grd_cx', cx)
         call w_dp(u, row_id, 'renka_db', trim(lbl), 'grd_cy', cy)
         call CS2HES_db(qx(k), qy(k), n, x, y, f, nr, lcell, lnext, xmin, ymin, dx, dy, rmax, rw, a, c, cx, cy, cxx, cxy, cyy, ier)
         call w_i32(u, row_id, 'renka_db', trim(lbl), 'hes_ier', ier)
         call w_dp(u, row_id, 'renka_db', trim(lbl), 'hes_c', c)
         call w_dp(u, row_id, 'renka_db', trim(lbl), 'hes_cxx', cxx)
         call w_dp(u, row_id, 'renka_db', trim(lbl), 'hes_cxy', cxy)
         call w_dp(u, row_id, 'renka_db', trim(lbl), 'hes_cyy', cyy)
      end do

      ! LNP == LMAX branch (N=15, NC=12, NW=12) + near-collinear Marquardt stabilization (St::L6 / St::L7)
      rw15 = 0.0_dp; a15 = 0.0_dp
      do k = 1, n15
         x15(k) = 0.05_dp * dble(k - 1)
         y15(k) = 0.1_dp * x15(k) + 2.0e-2_dp * sin(3.0_dp * dble(k))
         f15(k) = x15(k)**2 + y15(k)
      end do
      call do_CSHEP2_db(n15, x15, y15, f15, 12, 12, nr, lcell15, lnext15, xmin, ymin, dx, dy, rmax, rw15, a15, ier)
      call w_i32(u, row_id, 'renka_db', 'lmax_stab', 'ier', ier)
      call w_dp(u, row_id, 'renka_db', 'lmax_stab', 'rw1', rw15(1))
      if (ier == 0) call w_dp(u, row_id, 'renka_db', 'lmax_stab', 'a1_1', a15(1, 1))

      ! Exact collinear -> ier=3
      do k = 1, n15
         xcol(k) = dble(k)
         ycol(k) = 2.0_dp * dble(k) + 1.0_dp
         fcol(k) = dble(k)
      end do
      call do_CSHEP2_db(n15, xcol, ycol, fcol, 10, 10, nr, lcell15, lnext15, xmin, ymin, dx, dy, rmax, rw15, a15, ier)
      call w_i32(u, row_id, 'renka_db', 'err_collinear', 'ier', ier)

      ! Duplicate node -> ier=2, bad NC -> ier=1
      x15(2) = x15(1); y15(2) = y15(1)
      call do_CSHEP2_db(n15, x15, y15, f15, 10, 10, nr, lcell15, lnext15, xmin, ymin, dx, dy, rmax, rw15, a15, ier)
      call w_i32(u, row_id, 'renka_db', 'err_dup', 'ier', ier)
      call do_CSHEP2_db(n15, x15, y15, f15, 5, 10, nr, lcell15, lnext15, xmin, ymin, dx, dy, rmax, rw15, a15, ier)
      call w_i32(u, row_id, 'renka_db', 'err_nc', 'ier', ier)

      ! Direct support routines: STORE2_db, GETNP2_db, SETUP2_db, GIVENS_db, ROTATE_db
      call STORE2_db(n, x, y, nr, lcell, lnext, xmin, ymin, dx, dy, ier)
      call w_i32(u, row_id, 'renka_db', 'store2_ok', 'ier', ier)
      do k = 1, 5
         call GETNP2_db(0.42_dp, 0.63_dp, x, y, nr, lcell, lnext, xmin, ymin, dx, dy, np, dsq)
         write(lbl, '(A,I0)') 'getnp2_', k
         call w_i32(u, row_id, 'renka_db', trim(lbl), 'np', np)
         call w_dp(u, row_id, 'renka_db', trim(lbl), 'dsq', dsq)
      end do
      call SETUP2_db(0.4_dp, 0.5_dp, 1.2_dp, 0.6_dp, 0.7_dp, 1.9_dp, 2.0_dp, 4.0_dp, 8.0_dp, 1.5_dp, srow)
      call w_dp(u, row_id, 'renka_db', 'setup2_in', 'r1', srow(1))
      call w_dp(u, row_id, 'renka_db', 'setup2_in', 'r10', srow(10))
      call SETUP2_db(0.4_dp, 0.5_dp, 1.2_dp, 5.0_dp, 5.0_dp, 1.9_dp, 2.0_dp, 4.0_dp, 8.0_dp, 1.5_dp, srow)
      call w_dp(u, row_id, 'renka_db', 'setup2_out', 'r1', srow(1))
      gv_a = 3.0_dp; gv_b = 4.0_dp
      call GIVENS_db(gv_a, gv_b, gv_c, gv_s)
      call w_dp(u, row_id, 'renka_db', 'givens_lt', 'a', gv_a)
      call w_dp(u, row_id, 'renka_db', 'givens_lt', 'b', gv_b)
      call w_dp(u, row_id, 'renka_db', 'givens_lt', 'c', gv_c)
      call w_dp(u, row_id, 'renka_db', 'givens_lt', 's', gv_s)
      gv_a = 5.0_dp; gv_b = -2.0_dp
      call GIVENS_db(gv_a, gv_b, gv_c, gv_s)
      call w_dp(u, row_id, 'renka_db', 'givens_gt', 'a', gv_a)
      call w_dp(u, row_id, 'renka_db', 'givens_gt', 'c', gv_c)
      vx = [1.0_dp, 2.0_dp, 3.0_dp, 4.0_dp]
      vy = [-1.0_dp, 0.5_dp, 2.5_dp, -3.0_dp]
      call ROTATE_db(4, gv_c, gv_s, vx, vy)
      call w_dp(u, row_id, 'renka_db', 'rotate', 'x3', vx(3))
      call w_dp(u, row_id, 'renka_db', 'rotate', 'y4', vy(4))

      ! _sg twins
      xs = real(x); ys = real(y)
      do k = 1, n
         fs(k) = real(sin(2.0_dp*x(k)) * cos(3.0_dp*y(k)) + 0.5_dp*x(k)**3 - 0.3_dp*y(k)**2)
      end do
      call interp_CSHEP2_sg(n, xs, ys, fs, 17, 20, nr, lcell, lnext, xmins, ymins, dxs, dys, rmaxs, rws, as, ier)
      call w_i32(u, row_id, 'renka_sg', 'fit_35', 'ier', ier)
      call w_sp(u, row_id, 'renka_sg', 'fit_35', 'rmax', rmaxs)
      call w_sp(u, row_id, 'renka_sg', 'fit_35', 'a5_1', as(5, 1))
      do k = 1, 5
         write(lbl, '(A,I0)') 'eval_', k
         vals = interp_CS2VAL_sg(real(qx(k)), real(qy(k)), n, xs, ys, fs, nr, lcell, lnext, &
            xmins, ymins, dxs, dys, rmaxs, rws, as, ier)
         call w_i32(u, row_id, 'renka_sg', trim(lbl), 'val_ier', ier)
         call w_sp(u, row_id, 'renka_sg', trim(lbl), 'val', vals)
         call interp_CS2GRD_sg(real(qx(k)), real(qy(k)), n, xs, ys, fs, nr, lcell, lnext, &
            xmins, ymins, dxs, dys, rmaxs, rws, as, cs, cxs, cys, ier)
         call w_i32(u, row_id, 'renka_sg', trim(lbl), 'grd_ier', ier)
         call w_sp(u, row_id, 'renka_sg', trim(lbl), 'grd_cx', cxs)
         call CS2HES_sg(real(qx(k)), real(qy(k)), n, xs, ys, fs, nr, lcell, lnext, &
            xmins, ymins, dxs, dys, rmaxs, rws, as, cs, cxs, cys, cxxs, cxys, cyys, ier)
         call w_i32(u, row_id, 'renka_sg', trim(lbl), 'hes_ier', ier)
         call w_sp(u, row_id, 'renka_sg', trim(lbl), 'hes_cxx', cxxs)
         call w_sp(u, row_id, 'renka_sg', trim(lbl), 'hes_cyy', cyys)
      end do

      x15s = real(x15); y15s = real(y15); f15s = real(f15)
      rw15s = 0.0; a15s = 0.0
      do k = 1, n15
         x15s(k) = 0.05 * real(k - 1)
         y15s(k) = real(0.1_dp * dble(x15s(k)) + 2.0e-2_dp * sin(3.0_dp * dble(k)))
         f15s(k) = x15s(k)**2 + y15s(k)
      end do
      call do_CSHEP2_sg(n15, x15s, y15s, f15s, 12, 12, nr, lcell15, lnext15, &
         xmins, ymins, dxs, dys, rmaxs, rw15s, a15s, ier)
      call w_i32(u, row_id, 'renka_sg', 'lmax_stab', 'ier', ier)
      if (ier == 0) call w_sp(u, row_id, 'renka_sg', 'lmax_stab', 'a1_1', a15s(1, 1))

      xcols = real(xcol); ycols = real(ycol); fcols = real(fcol)
      call do_CSHEP2_sg(n15, xcols, ycols, fcols, 10, 10, nr, lcell15, lnext15, &
         xmins, ymins, dxs, dys, rmaxs, rw15s, a15s, ier)
      call w_i32(u, row_id, 'renka_sg', 'err_collinear', 'ier', ier)

      call STORE2_sg(n, xs, ys, nr, lcell, lnext, xmins, ymins, dxs, dys, ier)
      call w_i32(u, row_id, 'renka_sg', 'store2_ok', 'ier', ier)
      call GETNP2_sg(0.42, 0.63, xs, ys, nr, lcell, lnext, xmins, ymins, dxs, dys, np, dsqs)
      call w_i32(u, row_id, 'renka_sg', 'getnp2_1', 'np', np)
      call w_sp(u, row_id, 'renka_sg', 'getnp2_1', 'dsq', dsqs)
      call SETUP2_sg(0.4, 0.5, 1.2, 0.6, 0.7, 1.9, 2.0, 4.0, 8.0, 1.5, srows)
      call w_sp(u, row_id, 'renka_sg', 'setup2_in', 'r1', srows(1))
      gvs_a = 3.0; gvs_b = 4.0
      call GIVENS_sg(gvs_a, gvs_b, gvs_c, gvs_s)
      call w_sp(u, row_id, 'renka_sg', 'givens_lt', 'a', gvs_a)
      call w_sp(u, row_id, 'renka_sg', 'givens_lt', 'c', gvs_c)
      vxs = [1.0, 2.0, 3.0, 4.0]; vys = [-1.0, 0.5, 2.5, -3.0]
      call ROTATE_sg(4, gvs_c, gvs_s, vxs, vys)
      call w_sp(u, row_id, 'renka_sg', 'rotate', 'x3', vxs(3))
   end subroutine emit_renka

end program gen_interp_2d_r2_oracles
