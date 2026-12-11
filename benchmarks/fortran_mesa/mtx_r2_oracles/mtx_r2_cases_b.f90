! SPDX-License-Identifier: GPL-3.0-or-later
! Phase B Round 2-A oracle cases (Part B):
! - my_lapack95.f90 (22 applicable routines)
! - mtx_solve_routines.inc (21 routines via mtx_solve_inc_mod)
! - bcyclic, decsol, tridiag, and 3-point jacobian copy helpers

module mtx_r2_cases_b

   use const_def, only: dp
   use iso_fortran_env, only: int64
   use mtx_def
   use mtx_lib
   use my_lapack95
   use bcyclic
   use mtx_r2_io
   use mtx_r2_cases_a, only: BITS_NEG0, BITS_POS0, BITS_PINF, BITS_NINF, BITS_QNAN, BITS_SNAN, BITS_SUBN, det_val
   use mtx_solve_inc_mod, only: &
      inc_my_getf2 => my_getf2, inc_my_getf2_n4 => my_getf2_n4, inc_my_getf2_n5 => my_getf2_n5, &
      inc_my_getf2_no_pivot => my_getf2_no_pivot, inc_my_laswp => my_laswp, &
      inc_my_getrs => my_getrs, inc_my_getrs1 => my_getrs1, &
      inc_my_getrs1_n4 => my_getrs1_n4, inc_my_getrs1_n5 => my_getrs1_n5, &
      inc_my_getrs_no_pivot => my_getrs_no_pivot, inc_my_getrs1_no_pivot => my_getrs1_no_pivot, &
      inc_my_gemm => my_gemm, inc_my_gemm0_p1 => my_gemm0_p1, &
      inc_my_gemm_p1 => my_gemm_p1, inc_my_gemm_plus_mm => my_gemm_plus_mm, &
      inc_my_gemv => my_gemv, inc_my_gemv_mv => my_gemv_mv, &
      inc_my_gemv_p1 => my_gemv_p1, inc_my_gemv_p_mv => my_gemv_p_mv, &
      inc_qrdcmp => qrdcmp, inc_qrsolv => qrsolv, &
      tridiag_work_sizes, tridiag_zwork_sizes
   implicit none

contains

   subroutine run_all_cases_b()
      call emit_my_lapack95_blas()
      call emit_my_lapack95_lu()
      call emit_my_lapack95_general_lu()
      call emit_solve_inc_cases()
      call emit_bcyclic_and_decsol()
   end subroutine run_all_cases_b

   subroutine emit_my_lapack95_blas()
      integer :: c, m, n, k, lda, ldb, ldc, i, j, k1, k2, incx
      real(dp), allocatable :: a(:,:), b(:,:), cm(:,:), c_in(:,:), d(:,:), e(:,:)
      real(dp), allocatable :: x(:), z(:), y(:), y_in(:)
      integer, allocatable :: ipiv(:)
      character(len=32) :: cid
      integer :: empty_i(0)

      ! 1. my_gemm, my_gemm0, my_gemm0_p1, my_gemm_p1, my_gemm_plus_mm
      do c = 1, 3
         select case (c)
         case (1); m = 3; n = 4; k = 2; lda = 4; ldb = 3; ldc = 5 ! rectangular + padded
         case (2); m = 4; n = 4; k = 4; lda = 4; ldb = 4; ldc = 4 ! zeros paired w/ NaN/Inf
         case (3); m = 5; n = 3; k = 5; lda = 5; ldb = 5; ldc = 5
         end select
         write(cid, '(A,I0)') 'l95mm_', c
         allocate(a(lda,k), b(ldb,n), cm(ldc,n), c_in(ldc,n), d(m,k), e(k,n))
         a = 0.0_dp; b = 0.0_dp; c_in = 0.0_dp; d = 0.0_dp; e = 0.0_dp
         do j = 1, k
            do i = 1, m
               a(i,j) = det_val(i*3 + j*7 + c, merge(1, 0, c == 2 .and. j == 2))
               d(i,j) = det_val(i*5 + j*2 + c, 0)
            end do
         end do
         do j = 1, n
            do i = 1, k
               if (c == 2 .and. i == 2) then
                  b(i,j) = 0.0_dp
               else
                  b(i,j) = det_val(i*11 + j*3 + c, 0)
               end if
               e(i,j) = det_val(i*7 + j*5 + c, 0)
            end do
            do i = 1, m
               c_in(i,j) = det_val(i + j*9 + c, 0)
            end do
         end do

         cm = c_in
         call my_gemm0(m, n, k, a, lda, b, ldb, cm, ldc)
         call write_row_dp('my_gemm0', cid, 0, [m, n, k, lda, ldb, ldc], empty_i, &
            [pack(a,.true.), pack(b,.true.), pack(c_in,.true.)], empty_i, pack(cm,.true.))
         deallocate(a, b, cm, c_in, d, e)
      end do

      ! 2. my_laswp, my_laswp_4_by_1, my_laswp_5_by_1, my_laswp_4_by_4, my_laswp_5_by_5
      do c = 1, 2
         n = merge(35, 6, c == 1); lda = 6; k1 = 1; k2 = 4; incx = merge(1, -1, c == 1)
         write(cid, '(A,I0)') 'l95sw_', c
         allocate(a(lda, n), b(lda, n), ipiv(4))
         ipiv = [3, 4, 3, 4]
         do j = 1, n
            do i = 1, lda
               b(i,j) = dble(i) + 0.01_dp * dble(j)
            end do
         end do
         a = b
         call my_laswp(n, a, lda, k1, k2, ipiv, incx)
         call write_row_dp('my_laswp', cid, 0, [n, lda, k1, k2, incx], ipiv, pack(b,.true.), empty_i, pack(a,.true.))
         deallocate(a, b, ipiv)
      end do

      ! Fixed 4x1, 4x4, 5x1, 5x5 laswp with padded lda=6
      allocate(a(6, 5), b(6, 5), ipiv(5))
      ipiv = [4, 3, 5, 4, 5]
      do j = 1, 5
         do i = 1, 6
            b(i,j) = dble(i*10 + j)
         end do
      end do
      a = b
      call my_laswp_4_by_1(a(:,1:1), 6, [4, 2, 4, 4])
      call write_row_dp('my_laswp_4_by_1', 'sw41', 0, [6], [4, 2, 4, 4], pack(b(:,1:1),.true.), empty_i, pack(a(:,1:1),.true.))
      a = b
      call my_laswp_4_by_4(a(:,1:4), 6, [4, 2, 4, 4])
      call write_row_dp('my_laswp_4_by_4', 'sw44', 0, [6], [4, 2, 4, 4], pack(b(:,1:4),.true.), empty_i, pack(a(:,1:4),.true.))
      a = b
      call my_laswp_5_by_1(a(:,1:1), 6, ipiv)
      call write_row_dp('my_laswp_5_by_1', 'sw51', 0, [6], ipiv, pack(b(:,1:1),.true.), empty_i, pack(a(:,1:1),.true.))
      a = b
      call my_laswp_5_by_5(a(:,1:5), 6, ipiv)
      call write_row_dp('my_laswp_5_by_5', 'sw55', 0, [6], ipiv, pack(b(:,1:5),.true.), empty_i, pack(a(:,1:5),.true.))
      deallocate(a, b, ipiv)
   end subroutine emit_my_lapack95_blas

   subroutine emit_my_lapack95_lu()
      integer :: c, m, lda, ldb, nrhs, info, i, j
      real(dp) :: dlamch, sfmin
      real(dp), allocatable, target :: a_in(:,:), a(:,:), b_in(:,:), b(:,:)
      integer, allocatable, target :: ipiv(:)
      real(dp), pointer :: p_a(:,:), p_b(:,:)
      integer, pointer :: p_ipiv(:)
      character(len=32) :: cid
      integer :: empty_i(0)

      sfmin = dlamch('S')

      ! (live my_getf2/my_getf2_95/my_getrs/my_getrs_95 omitted: structural dense::dgetrf/dgetrs departure)
      ! 2. Direct specialized 4x4, 4x1, 5x5, 5x1 calls (including padded lda=6 w/ zero padding rows!)
      do c = 1, 3
         ! 4x4 / 4x1
         lda = merge(4, 6, c /= 2); ldb = merge(4, 5, c /= 2)
         allocate(a_in(lda,4), a(lda,4), b_in(ldb,4), b(ldb,4), ipiv(4))
         a_in = 0.0_dp; b_in = 0.0_dp
         do j = 1, 4
            do i = 1, 4
               a_in(i,j) = merge(4.0_dp, det_val(i*3 + j*7 + c, 0), i == j)
               b_in(i,j) = det_val(i*5 + j*2 + c, 0)
            end do
         end do
         if (c == 1) then
            a_in(1,1) = 0.1_dp; a_in(4,1) = 6.0_dp
         else if (c == 3) then
            a_in(1,1) = bits_to_dp(BITS_QNAN); a_in(3,1) = 3.0_dp
            a_in(:,4) = 0.0_dp ! zero pivot col 4
         end if
         write(cid, '(A,I0)') 'sp4_', c
         a = a_in; ipiv = 0
         call my_getf2_4_by_4(a, lda, ipiv, sfmin, info)
         call write_row_dp('my_getf2_4_by_4', cid, info, [lda], empty_i, [sfmin, pack(a_in,.true.)], ipiv, pack(a,.true.))
         if (c /= 3) then
            b = b_in; p_a => a; p_b => b; p_ipiv => ipiv
            call my_getrs_4_by_4(p_a, lda, p_ipiv, p_b, ldb, info)
            call write_row_dp('my_getrs_4_by_4', cid, info, [lda, ldb], ipiv, [pack(a,.true.), pack(b_in,.true.)], &
               empty_i, pack(b,.true.))
            b(:,1:1) = b_in(:,1:1); p_b => b(:,1:1)
            call my_getrs_4_by_1(p_a, lda, p_ipiv, p_b, ldb, info)
            call write_row_dp('my_getrs_4_by_1', cid, info, [lda, ldb], ipiv, [pack(a,.true.), pack(b_in(:,1:1),.true.)], &
               empty_i, pack(b(:,1:1),.true.))
         end if
         deallocate(a_in, a, b_in, b, ipiv)

         ! 5x5 / 5x1
         lda = merge(5, 6, c /= 2); ldb = merge(5, 6, c /= 2)
         allocate(a_in(lda,5), a(lda,5), b_in(ldb,5), b(ldb,5), ipiv(5))
         a_in = 0.0_dp; b_in = 0.0_dp
         do j = 1, 5
            do i = 1, 5
               a_in(i,j) = merge(4.0_dp, det_val(i*7 + j*3 + c, 0), i == j)
               b_in(i,j) = det_val(i*2 + j*9 + c, 0)
            end do
         end do
         if (c == 3) then
            ! Exact #1342 subnormal col 3!
            a_in = 0.0_dp
            a_in(1,1) = 4.0_dp; a_in(2,2) = 4.0_dp
            a_in(3,3) = 1.0e-312_dp; a_in(4,3) = 2.0e-312_dp; a_in(5,3) = 0.5e-312_dp
            a_in(4,4) = 3.0_dp; a_in(5,5) = 2.0_dp
         end if
         write(cid, '(A,I0)') 'sp5_', c
         a = a_in; ipiv = 0
         call my_getf2_5_by_5(a, lda, ipiv, sfmin, info)
         call write_row_dp('my_getf2_5_by_5', cid, info, [lda], empty_i, [sfmin, pack(a_in,.true.)], ipiv, pack(a,.true.))
         b = b_in; p_a => a; p_b => b; p_ipiv => ipiv
         call my_getrs_5_by_5(p_a, lda, p_ipiv, p_b, ldb, info)
         call write_row_dp('my_getrs_5_by_5', cid, info, [lda, ldb], ipiv, [pack(a,.true.), pack(b_in,.true.)], &
            empty_i, pack(b,.true.))
         b(:,1:1) = b_in(:,1:1); p_b => b(:,1:1)
         call my_getrs_5_by_1(p_a, lda, p_ipiv, p_b, ldb, info)
         call write_row_dp('my_getrs_5_by_1', cid, info, [lda, ldb], ipiv, [pack(a,.true.), pack(b_in(:,1:1),.true.)], &
            empty_i, pack(b(:,1:1),.true.))
         deallocate(a_in, a, b_in, b, ipiv)
      end do
   end subroutine emit_my_lapack95_lu

   ! General my_getf2 / my_getrs (my_lapack95.f90:253-317, 954-1002), the dense
   ! kernels of mtx/private/bcyclic.f90 (#1616): the 4x4 and 5x5 dispatch, the
   ! 5-way unrolled scale loop, the sfmin divide branch (subnormal pivot
   ! column), info reset per column, padded lda, and nrhs = 1, 2 and m.
   subroutine emit_my_lapack95_general_lu()
      integer :: c, m, lda, nrhs, info, i, j, r
      real(dp) :: dlamch, sfmin
      real(dp), allocatable, target :: a_in(:,:), a(:,:), b_in(:,:), b(:,:)
      integer, allocatable, target :: ipiv(:)
      real(dp), pointer :: p_a(:,:), p_b(:,:)
      integer, pointer :: p_ipiv(:)
      character(len=32) :: cid
      integer :: empty_i(0)

      sfmin = dlamch('S')
      ! Case 1 (m = lda = 3, no special column) is dropped: its my_getf2 row
      ! equals the lu_1 row of emit_getf2_getrs in mtx_r2_cases_c.f90.
      do c = 2, 8
         select case (c)
         case (2); m = 3; lda = 3 ! subnormal first column: sfmin divide branch
         case (3); m = 4; lda = 4 ! dispatches to my_getf2_4_by_4
         case (4); m = 5; lda = 5 ! dispatches to my_getf2_5_by_5
         case (5); m = 6; lda = 6 ! one full 5-way unrolled group at j = 1
         case (6); m = 7; lda = 8 ! mod(n,5) = 1 prefix, padded lda
         case (7); m = 6; lda = 6 ! zero column 3: info reset by later columns
         case (8); m = 3; lda = 3 ! zero last column: info = 3 survives
         end select
         allocate(a_in(lda,m), a(lda,m), ipiv(m))
         a_in = 0.0_dp
         do j = 1, m
            do i = 1, m
               a_in(i,j) = merge(3.0_dp + 0.5_dp*dble(i), det_val(i*5 + j*3 + c, 0), i == j)
            end do
         end do
         if (c == 2) then
            a_in(1,1) = 3.0e-310_dp; a_in(2,1) = -1.0e-310_dp; a_in(3,1) = 2.0e-310_dp
         else if (c == 7) then
            a_in(1:m,3) = 0.0_dp
         else if (c == 8) then
            a_in(1:m,3) = 0.0_dp
         end if
         write(cid, '(A,I0)') 'gen_', c
         a = a_in; ipiv = 0
         call my_getf2(m, a, lda, ipiv, sfmin, info)
         call write_row_dp('my_getf2', cid, info, [m, lda], empty_i, [sfmin, pack(a_in,.true.)], ipiv, pack(a,.true.))
         do r = 1, 3
            select case (r)
            case (1); nrhs = 1
            case (2); nrhs = 2
            case (3); nrhs = m
            end select
            allocate(b_in(m,nrhs), b(m,nrhs))
            do j = 1, nrhs
               do i = 1, m
                  b_in(i,j) = det_val(i*7 + j*3 + c + r, 0)
               end do
            end do
            b = b_in; p_a => a; p_b => b; p_ipiv => ipiv
            call my_getrs(m, nrhs, p_a, lda, p_ipiv, p_b, m, info)
            write(cid, '(A,I0,A,I0)') 'gen_', c, '_r', nrhs
            call write_row_dp('my_getrs', cid, info, [m, nrhs, lda, m], ipiv, [pack(a,.true.), pack(b_in,.true.)], &
               empty_i, pack(b,.true.))
            deallocate(b_in, b)
         end do
         deallocate(a_in, a, ipiv)
      end do
   end subroutine emit_my_lapack95_general_lu

   subroutine emit_solve_inc_cases()
      integer :: c, m, n, k, lda, ldb, ldc, nrhs, info, i, j
      real(dp), allocatable :: a_in(:,:), a(:,:), b_in(:,:), b(:,:), cm(:,:), c_in(:,:), d(:,:), e(:,:)
      real(dp), allocatable :: x(:), z(:), y(:), y_in(:), cv(:), dv(:)
      integer, allocatable :: ipiv(:)
      logical :: sing
      character(len=32) :: cid
      integer :: empty_i(0)

      ! (live inc:my_getf2/inc:my_getrs/inc:my_getrs1/inc:my_gemm*/inc:my_gemv* omitted: live target uses dense::dgetrf/square blocks)
      ! 2. inc:my_getf2_n4, inc:my_getrs1_n4, inc:my_getf2_n5, inc:my_getrs1_n5
      do c = 1, 2
         write(cid, '(A,I0)') 'inc_n4_', c
         allocate(a_in(4,4), a(4,4), y(4), x(4), ipiv(4))
         do j = 1, 4
            do i = 1, 4
               a_in(i,j) = merge(4.0_dp, det_val(i*3+j*7+c, 0), i == j)
            end do
            y(j) = det_val(j*11 + c, 0)
         end do
         if (c == 2) a_in(:,2) = 0.0_dp ! test info=0 reset!
         a = a_in; ipiv = 0
         call inc_my_getf2_n4(a, ipiv, info)
         call write_row_dp('inc:my_getf2_n4', cid, info, empty_i, empty_i, pack(a_in,.true.), ipiv, pack(a,.true.))
         if (c == 1) then
            x = y
            call inc_my_getrs1_n4(a, ipiv, x, info)
            call write_row_dp('inc:my_getrs1_n4', cid, info, empty_i, ipiv, [pack(a,.true.), y], empty_i, x)
         end if
         deallocate(a_in, a, y, x, ipiv)

         write(cid, '(A,I0)') 'inc_n5_', c
         allocate(a_in(5,5), a(5,5), y(5), x(5), ipiv(5))
         do j = 1, 5
            do i = 1, 5
               a_in(i,j) = merge(4.5_dp, det_val(i*7+j*2+c, 0), i == j)
            end do
            y(j) = det_val(j*13 + c, 0)
         end do
         if (c == 2) a_in(:,3) = 0.0_dp ! test info=0 reset!
         a = a_in; ipiv = 0
         call inc_my_getf2_n5(a, ipiv, info)
         call write_row_dp('inc:my_getf2_n5', cid, info, empty_i, empty_i, pack(a_in,.true.), ipiv, pack(a,.true.))
         if (c == 1) then
            x = y
            call inc_my_getrs1_n5(a, ipiv, x, info)
            call write_row_dp('inc:my_getrs1_n5', cid, info, empty_i, ipiv, [pack(a,.true.), y], empty_i, x)
         end if
         deallocate(a_in, a, y, x, ipiv)
      end do

      ! 3. no_pivot variants + inc:my_laswp
      m = 4; lda = 5; nrhs = 3
      allocate(a_in(lda,m), a(lda,m), b_in(lda,nrhs), b(lda,nrhs), x(m), y(m))
      a_in = 0.0_dp; b_in = 0.0_dp
      do j = 1, m
         do i = 1, m
            a_in(i,j) = merge(3.0_dp, det_val(i*3 + j*5, 0), i == j)
         end do
         y(j) = det_val(j*3, 0)
      end do
      do j = 1, nrhs
         do i = 1, m
            b_in(i,j) = det_val(i*5 + j, 0)
         end do
      end do
      a = a_in
      call inc_my_getf2_no_pivot(m, a, lda, info)
      call write_row_dp('inc:my_getf2_no_pivot', 'np_1', info, [m, lda], empty_i, pack(a_in,.true.), empty_i, pack(a,.true.))
      b = b_in
      call inc_my_getrs_no_pivot(m, nrhs, a, lda, b, lda, info)
      call write_row_dp('inc:my_getrs_no_pivot', 'np_1', info, [m, nrhs, lda, lda], empty_i, &
         [pack(a,.true.), pack(b_in,.true.)], empty_i, pack(b,.true.))
      x = y
      call inc_my_getrs1_no_pivot(m, a, lda, x, m, info)
      call write_row_dp('inc:my_getrs1_no_pivot', 'np_1', info, [m, lda, m], empty_i, [pack(a,.true.), y], empty_i, x)
      deallocate(a_in, a, b_in, b, x, y)

      ! inc:my_laswp (n=35)
      allocate(a(5,35), a_in(5,35), ipiv(4))
      ipiv = [4, 3, 3, 4]
      do j = 1, 35
         do i = 1, 5
            a_in(i,j) = dble(i) + 0.02_dp * dble(j)
         end do
      end do
      a = a_in
      call inc_my_laswp(35, a, 5, 1, 4, ipiv, 1)
      call write_row_dp('inc:my_laswp', 'inc_sw_1', 0, [35, 5, 1, 4, 1], ipiv, pack(a_in,.true.), empty_i, pack(a,.true.))
      a = a_in
      call inc_my_laswp(35, a, 5, 1, 4, ipiv, -1)
      call write_row_dp('inc:my_laswp', 'inc_sw_2', 0, [35, 5, 1, 4, -1], ipiv, pack(a_in,.true.), empty_i, pack(a,.true.))
      deallocate(a, a_in, ipiv)

      ! 5. inc:qrdcmp & inc:qrsolv
      do c = 1, 4
         select case (c)
         case (1); m = 1
         case (2); m = 4
         case (3); m = 4 ! singular col + zero!
         case (4); m = 4 ! NaN in col 1 (tests f_max_mesa NaN order in qrdcmp!)
         end select
         write(cid, '(A,I0)') 'qr_', c
         allocate(a_in(m,m), a(m,m), cv(m), dv(m), y(m), x(m))
         do j = 1, m
            do i = 1, m
               a_in(i,j) = merge(3.0_dp, det_val(i*3 + j*7 + c, 0), i == j)
            end do
            y(j) = det_val(j*5 + c, 0)
         end do
         if (c == 3) a_in(:, 2) = 0.0_dp
         if (c == 4) a_in(1, 1) = bits_to_dp(BITS_QNAN)
         a = a_in; cv = 0.0_dp; dv = 0.0_dp
         call inc_qrdcmp(a, m, cv, dv, sing)
         call write_row_dp('inc:qrdcmp', cid, merge(1, 0, sing), [m], empty_i, pack(a_in,.true.), &
            empty_i, [pack(a,.true.), cv, dv])
         if (.not. sing .and. c /= 4) then
            x = y
            call inc_qrsolv(a, m, cv, dv, x)
            call write_row_dp('inc:qrsolv', cid, 0, [m], empty_i, [pack(a,.true.), cv, dv, y], empty_i, x)
         end if
         deallocate(a_in, a, cv, dv, y, x)
      end do
   end subroutine emit_solve_inc_cases

   subroutine emit_bcyclic_and_decsol()
      integer :: c, nvar, nz, ierr, i, j, k, n, ndim, ml, mu, lcd, lrd, lid, idiag, ldA, ne
      real(dp), allocatable, target :: lblk(:), dblk(:), ublk(:), brhs(:), l_s(:), d_s(:), u_s(:), r_s(:), rp(:)
      real(dp), pointer :: p_l(:), p_d(:), p_u(:), p_r(:), p_rp(:), p_a(:), p_b(:)
      integer, allocatable, target :: ipiv(:), ip(:)
      integer, pointer :: p_ipiv(:), p_ip(:)
      real(dp), allocatable, target :: a_arr(:), a_s(:), b_arr(:), b_s(:), ar(:,:), ai(:,:), br(:), bi(:)
      complex(dp), allocatable, target :: cpar(:)
      complex(dp), pointer :: p_cpar(:)
      real(dp), allocatable :: a2(:,:), a2_in(:,:), em1(:,:,:), e00(:,:,:), ep1(:,:,:)
      character(len=32) :: cid
      integer :: empty_i(0)
      real(dp) :: empty_r(0)

      ! 1. bcyclic_factor, bcyclic_solve, bcyclic_dble_decsolblk, bcyclic_dble_work_sizes
      call bcyclic_dble_work_sizes(4, 9, lrd, lid)
      call write_row_dp('bcyclic_dble_work_sizes', 'bws_1', 0, [4, 9], empty_i, empty_r, [lrd, lid], empty_r)

      do c = 1, 6
         select case (c)
         case (1); nvar = 2; nz = 1
         case (2); nvar = 3; nz = 5
         case (3); nvar = 4; nz = 4
         case (4); nvar = 5; nz = 8
         case (5); nvar = 6; nz = 9
         case (6); nvar = 2; nz = 17
         end select
         write(cid, '(A,I0)') 'bcy_', c
         allocate(l_s(nvar*nvar*nz), d_s(nvar*nvar*nz), u_s(nvar*nvar*nz), r_s(nvar*nz))
         allocate(lblk(nvar*nvar*nz), dblk(nvar*nvar*nz), ublk(nvar*nvar*nz), brhs(nvar*nz))
         allocate(ipiv(nvar*nz), rp(1), ip(1))
         l_s = 0.0_dp; u_s = 0.0_dp
         do k = 1, nz
            do j = 1, nvar
               r_s(j + (k-1)*nvar) = 1.0_dp + 0.125_dp * dble(j + k)
               do i = 1, nvar
                  d_s(i + (j-1)*nvar + (k-1)*nvar*nvar) = merge(5.0_dp + 0.2_dp*dble(i), det_val(i*3+j*5+k+c, 0), i == j)
                  if (k > 1) l_s(i + (j-1)*nvar + (k-1)*nvar*nvar) = 0.25_dp * det_val(i*7+j*2+k+c, 0)
                  if (k < nz) u_s(i + (j-1)*nvar + (k-1)*nvar*nvar) = 0.25_dp * det_val(i*5+j*11+k+c, 0)
               end do
            end do
         end do
         lblk = l_s; dblk = d_s; ublk = u_s; brhs = r_s; ipiv = 0
         p_l => lblk; p_d => dblk; p_u => ublk; p_r => brhs; p_ipiv => ipiv; p_rp => rp; p_ip => ip
         call bcyclic_factor(p_l, p_d, p_u, p_ipiv, p_r, nvar, nz, .false., 0, p_rp, 0, p_ip, ierr)
         call bcyclic_solve(p_l, p_d, p_u, p_ipiv, p_r, nvar, nz, .false., 0, p_rp, 0, p_ip, ierr)
         call write_row_dp('bcyclic_solve', cid, ierr, [nvar, nz], ipiv, [l_s, d_s, u_s, r_s], empty_i, brhs)
         call bcyclic_deallocate(p_l, p_d, p_u, p_ipiv, p_r, nvar, nz, .false., 0, p_rp, 0, p_ip, ierr)

         ! Also drive bcyclic_dble_decsolblk (iop=0,1,2) for c <= 3
         if (c <= 3) then
            lblk = l_s; dblk = d_s; ublk = u_s; brhs = r_s; ipiv = 0
            call bcyclic_dble_decsolblk(0, 0, nvar, nz, p_l, p_d, p_u, p_r, p_ipiv, 0, p_rp, 0, p_ip, ierr)
            call bcyclic_dble_decsolblk(1, 0, nvar, nz, p_l, p_d, p_u, p_r, p_ipiv, 0, p_rp, 0, p_ip, ierr)
            call write_row_dp('bcyclic_dble_decsolblk', cid, ierr, [nvar, nz], empty_i, [l_s, d_s, u_s, r_s], empty_i, brhs)
            call bcyclic_dble_decsolblk(2, 0, nvar, nz, p_l, p_d, p_u, p_r, p_ipiv, 0, p_rp, 0, p_ip, ierr)
         end if
         deallocate(l_s, d_s, u_s, r_s, lblk, dblk, ublk, brhs, ipiv, rp, ip)
      end do

      ! 2. Work sizers + lapack_decsol + complex lapack_dec*
      call lapack_work_sizes(7, lrd, lid)
      call write_row_dp('lapack_work_sizes', 'lws_7', 0, [7], empty_i, empty_r, [lrd, lid], empty_r)
      call lapack_zwork_sizes(6, 6, 6, lcd, lrd, lid)
      call write_row_dp('lapack_zwork_sizes', 'lzws_d', 0, [6, 6, 6], empty_i, empty_r, [lcd, lrd, lid], empty_r)
      call lapack_zwork_sizes(6, 2, 1, lcd, lrd, lid)
      call write_row_dp('lapack_zwork_sizes', 'lzws_b', 0, [6, 2, 1], empty_i, empty_r, [lcd, lrd, lid], empty_r)
      call tridiag_work_sizes(10, lrd, lid)
      call write_row_dp('tridiag_work_sizes', 'tws_10', 0, [10], empty_i, empty_r, [lrd, lid], empty_r)
      call tridiag_zwork_sizes(10, lcd, lrd, lid)
      call write_row_dp('tridiag_zwork_sizes', 'tzws_10', 0, [10], empty_i, empty_r, [lcd, lrd, lid], empty_r)

      ! lapack_decsol: dense (ml=n) & banded (ml=1, mu=2)
      do c = 1, 2
         n = 5
         if (c == 1) then
            ml = n; mu = 0; ndim = 6 ! dense
         else
            ml = 1; mu = 2; ndim = 2*ml + mu + 2 ! banded padded
         end if
         write(cid, '(A,I0)') 'lds_', c
         allocate(a_s(ndim*n), a_arr(ndim*n), b_s(n), b_arr(n), ipiv(n), rp(1), ip(1))
         a_s = 0.0_dp
         do j = 1, n
            b_s(j) = 1.0_dp + 0.5_dp * dble(j)
            do i = 1, n
               if (c == 1) then
                  a_s(i + (j-1)*ndim) = merge(4.0_dp, det_val(i*3 + j*7, 0), i == j)
               else if (i >= max(1, j - mu) .and. i <= min(n, j + ml)) then
                  a_s(kl_row(ml, mu, i, j) + (j-1)*ndim) = merge(4.5_dp, det_val(i*5 + j*3, 0), i == j)
               end if
            end do
         end do
         a_arr = a_s; b_arr = b_s; ipiv = 0
         p_a => a_arr; p_b => b_arr; p_ipiv => ipiv; p_rp => rp; p_ip => ip
         call lapack_decsol(0, n, ndim, p_a, ml, mu, p_b, p_ipiv, 0, p_rp, 0, p_ip, ierr)
         call lapack_decsol(1, n, ndim, p_a, ml, mu, p_b, p_ipiv, 0, p_rp, 0, p_ip, ierr)
         call write_row_dp('lapack_decsol', cid, ierr, [n, ndim, ml, mu], empty_i, [a_s, b_s], ipiv, [a_arr, b_arr])
         call lapack_decsol(2, n, ndim, p_a, ml, mu, p_b, p_ipiv, 0, p_rp, 0, p_ip, ierr)
         deallocate(a_s, a_arr, b_s, b_arr, ipiv, rp, ip)
      end do

      ! Complex dense & banded decsolc / decc / decbc / solc / solbc
      do c = 1, 2
         n = 4
         if (c == 1) then
            ml = n; mu = n; ndim = n
         else
            ml = 1; mu = 1; ndim = 2*ml + mu + 1
         end if
         call lapack_zwork_sizes(n, mu, ml, lcd, lrd, lid)
         write(cid, '(A,I0)') 'lzc_', c
         allocate(ar(ndim,n), ai(ndim,n), a2(ndim,n), a2_in(ndim,n), br(n), bi(n), ipiv(n))
         allocate(cpar(lcd), rp(1), ip(1))
         ar = 0.0_dp; ai = 0.0_dp
         do j = 1, n
            br(j) = 1.0_dp + 0.25_dp * dble(j)
            bi(j) = -0.5_dp * dble(j)
            do i = 1, n
               if (c == 1) then
                  ar(i,j) = merge(4.0_dp, det_val(i*3 + j*7, 0), i == j)
                  ai(i,j) = merge(1.0_dp, 0.25_dp * det_val(i*5 + j, 0), i == j)
               else if (i >= max(1, j - mu) .and. i <= min(n, j + ml)) then
                  ar(ml+mu+1+i-j, j) = merge(4.0_dp, det_val(i*3 + j*7, 0), i == j)
                  ai(ml+mu+1+i-j, j) = merge(1.0_dp, 0.25_dp * det_val(i*5 + j, 0), i == j)
               end if
            end do
         end do
         a2 = ar; a2_in = ai; b_s_br: block
            real(dp) :: br0(n), bi0(n)
            br0 = br; bi0 = bi
            p_cpar => cpar; p_rp => rp; p_ip => ip; ipiv = 0
            if (c == 1) then
               call lapack_decc(n, ndim, ar, ai, ipiv, lcd, p_cpar, 0, p_rp, 0, p_ip, ierr)
               call write_row_dp('lapack_decc', cid, ierr, [n, ndim, lcd], empty_i, [pack(a2,.true.), pack(a2_in,.true.)], &
                  ipiv, [pack(ar,.true.), pack(ai,.true.)])
               call lapack_solc(n, ndim, ar, ai, br, bi, ipiv, lcd, p_cpar, 0, p_rp, 0, p_ip, ierr)
               call write_row_dp('lapack_solc', cid, ierr, [n, ndim, lcd], ipiv, &
                  [pack(ar,.true.), pack(ai,.true.), br0, bi0], empty_i, [br, bi])
            else
               call lapack_decbc(n, ndim, ar, ai, ml, mu, ipiv, lcd, p_cpar, 0, p_rp, 0, p_ip, ierr)
               call write_row_dp('lapack_decbc', cid, ierr, [n, ndim, ml, mu, lcd], empty_i, &
                  [pack(a2,.true.), pack(a2_in,.true.)], ipiv, [pack(ar,.true.), pack(ai,.true.)])
               call lapack_solbc(n, ndim, ar, ai, ml, mu, br, bi, ipiv, lcd, p_cpar, 0, p_rp, 0, p_ip, ierr)
               call write_row_dp('lapack_solbc', cid, ierr, [n, ndim, ml, mu, lcd], ipiv, &
                  [pack(ar,.true.), pack(ai,.true.), br0, bi0], empty_i, [br, bi])
            end if
            ar = a2; ai = a2_in; br = br0; bi = bi0; ipiv = 0
            call lapack_decsolc(0, n, ndim, ar, ai, ml, mu, br, bi, ipiv, lcd, p_cpar, 0, p_rp, 0, p_ip, ierr)
            call lapack_decsolc(1, n, ndim, ar, ai, ml, mu, br, bi, ipiv, lcd, p_cpar, 0, p_rp, 0, p_ip, ierr)
            call write_row_dp('lapack_decsolc', cid, ierr, [n, ndim, ml, mu, lcd], empty_i, &
               [pack(a2,.true.), pack(a2_in,.true.), br0, bi0], ipiv, [pack(ar,.true.), pack(ai,.true.), br, bi])
         end block b_s_br
         deallocate(ar, ai, a2, a2_in, br, bi, ipiv, cpar, rp, ip)
      end do

      ! 3. copy_one_to_3point_jacobian, copy_all_to_3point_jacobian
      nvar = 2; nz = 3; ne = 3; idiag = 4; ldA = 7 ! ii = eqn - var - nvar*dk + idiag spans 1..7 cleanly!
      allocate(a2(ldA, nvar*nz), em1(nvar,nvar,ne), e00(nvar,nvar,ne), ep1(nvar,nvar,ne))
      do k = 1, ne
         do j = 1, nvar
            do i = 1, nvar
               em1(i,j,k) = det_val(i*3 + j*5 + k*7, 0)
               e00(i,j,k) = det_val(i*7 + j*2 + k*11, 0)
               ep1(i,j,k) = det_val(i*11 + j*3 + k*13, 0)
            end do
         end do
      end do
      a2 = 0.0_dp
      call copy_one_to_3point_jacobian(nvar, nz, ldA, a2, idiag, 2, ne, em1, e00, ep1)
      call write_row_dp('copy_one_to_3point_jacobian', 'jac1', 0, [nvar, nz, ldA, idiag, 2, ne], empty_i, &
         [pack(em1,.true.), pack(e00,.true.), pack(ep1,.true.)], empty_i, pack(a2,.true.))
      a2 = bits_to_dp(BITS_SNAN)
      call copy_all_to_3point_jacobian(nvar, nz, ldA, a2, idiag, ne, em1, e00, ep1)
      call write_row_dp('copy_all_to_3point_jacobian', 'jacall', 0, [nvar, nz, ldA, idiag, ne], empty_i, &
         [pack(em1,.true.), pack(e00,.true.), pack(ep1,.true.)], empty_i, pack(a2,.true.))
      deallocate(a2, em1, e00, ep1)
   end subroutine emit_bcyclic_and_decsol

   pure integer function kl_row(ml, mu, i, j)
      integer, intent(in) :: ml, mu, i, j
      kl_row = ml + mu + 1 + i - j
   end function kl_row

end module mtx_r2_cases_b
