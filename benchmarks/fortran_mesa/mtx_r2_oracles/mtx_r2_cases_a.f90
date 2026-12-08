! SPDX-License-Identifier: GPL-3.0-or-later
! Phase B Round 2-A oracle cases (Part A):
! - mtx_support / mtx_formats band, dense, sparse, find_loc conversions & MV/MM/clip
! - pre_conditioners & DGBSVX_* wrappers & mtx_rcond*
! - block_tridiag MV & HB/block I/O & decsol_option*

module mtx_r2_cases_a

   use const_def, only: dp, qp
   use iso_fortran_env, only: int64
   use mtx_def
   use mtx_lib
   use mtx_support
   use pre_conditioners
   use dgbsvx_wrapper
   use mtx_r2_io
   implicit none

   integer(int64), parameter :: BITS_POS0 = int(Z'0000000000000000', int64)
   integer(int64), parameter :: BITS_NEG0 = int(Z'8000000000000000', int64)
   integer(int64), parameter :: BITS_PINF = int(Z'7FF0000000000000', int64)
   integer(int64), parameter :: BITS_NINF = int(Z'FFF0000000000000', int64)
   integer(int64), parameter :: BITS_QNAN = int(Z'7FF8000000000000', int64)
   integer(int64), parameter :: BITS_SNAN = int(Z'7FF4000000000000', int64)
   integer(int64), parameter :: BITS_NNAN = int(Z'FFF8000000000000', int64)
   integer(int64), parameter :: BITS_SUBN = int(Z'0000000000000005', int64)

contains

   function det_val(idx, mode) result(v)
      integer, intent(in) :: idx, mode
      real(dp) :: v
      if (mode == 0) then
         v = 0.25_dp * dble(mod(idx * 7 + 3, 19) - 9) + 0.125_dp * dble(mod(idx, 5) - 2)
      else if (mode == 1) then
         ! Edge mix with -0.0, +0.0, subnormal, Inf, qNaN, sNaN, finite
         select case (mod(idx, 11))
         case (0); v = bits_to_dp(BITS_NEG0)
         case (1); v = bits_to_dp(BITS_POS0)
         case (2); v = 1.5_dp
         case (3); v = -2.25_dp
         case (4); v = bits_to_dp(BITS_SUBN)
         case (5); v = bits_to_dp(BITS_PINF)
         case (6); v = bits_to_dp(BITS_QNAN)
         case (7); v = -0.375_dp
         case (8); v = bits_to_dp(BITS_NINF)
         case (9); v = bits_to_dp(BITS_SNAN)
         case default; v = 3.125_dp
         end select
      else
         v = dble(idx) * 0.5_dp
      end if
   end function det_val

   subroutine run_all_cases_a()
      call emit_band_dense_and_ops()
      call emit_sparse_conversions()
      call emit_find_loc_cases()
      call emit_precond_and_dgbsvx()
      call emit_block_mv_io_opts()
   end subroutine run_all_cases_a

   subroutine emit_band_dense_and_ops()
      integer :: c, n, ndim, ml, mu, ldab, nzmax, nz, ierr, i, j, k, m, total_nnz, dmat_nnz
      real(dp), allocatable :: a(:,:), ab(:,:), vals(:), x(:), cvec(:), b(:), b2(:,:)
      real(dp), allocatable :: lblk(:,:), dblk(:,:), ublk(:,:)
      real(dp), pointer :: p_a(:), p_x(:), p_c(:), p_b(:)
      integer, allocatable :: ptr(:), ind(:), ipiv(:)
      integer, dimension(4) :: nz_per_chunk, nz_start, nz_max_c, i_lo, i_hi
      logical :: diags
      character(len=32) :: cid
      integer :: empty_i(0)
      real(dp) :: empty_r(0), clip_lim

      ! 1. do_dense_to_band / dense_to_band / do_band_to_dense / band_to_dense
      do c = 1, 8
         select case (c)
         case (1); n = 0; ndim = 0; ml = 0; mu = 0; ldab = 1
         case (2); n = 1; ndim = 1; ml = 0; mu = 0; ldab = 1
         case (3); n = 2; ndim = 2; ml = 1; mu = 1; ldab = 3 ! ml+mu+1 > n -> ierr=-1
         case (4); n = 4; ndim = 4; ml = 1; mu = 1; ldab = 3
         case (5); n = 5; ndim = 7; ml = 2; mu = 1; ldab = 6 ! padded ndim & ldab
         case (6); n = 6; ndim = 6; ml = 0; mu = 2; ldab = 4
         case (7); n = 5; ndim = 5; ml = 1; mu = 2; ldab = 4 ! edge NaN/Inf/-0.0
         case (8); n = 3; ndim = 3; ml = 1; mu = 0; ldab = 2
         end select
         write(cid, '(A,I0)') 'bd_', c
         allocate(a(max(1,ndim), max(1,n)), ab(ldab, max(1,n)))
         a = bits_to_dp(BITS_SNAN)
         do j = 1, n
            do i = 1, n
               if (c == 7) then
                  a(i,j) = det_val(i*5 + j, 1)
               else
                  a(i,j) = det_val(i*3 + j*7, 0)
               end if
            end do
         end do
         ab = bits_to_dp(BITS_SNAN)
         call do_dense_to_band(n, ndim, a, ml, mu, ab, ldab, ierr)
         call write_row_dp('do_dense_to_band', cid, ierr, [n, ndim, ml, mu, ldab], empty_i, &
            pack(a(1:ndim,1:n), .true.), empty_i, pack(ab(1:ldab,1:n), .true.))
         ab = bits_to_dp(BITS_SNAN)
         call dense_to_band(n, ndim, a, ml, mu, ab, ldab, ierr)
         call write_row_dp('dense_to_band', cid, ierr, [n, ndim, ml, mu, ldab], empty_i, &
            pack(a(1:ndim,1:n), .true.), empty_i, pack(ab(1:ldab,1:n), .true.))

         ! band_to_dense from ab (set finite/edge band entries)
         ab = bits_to_dp(BITS_NEG0)
         do j = 1, n
            do i = max(1, j - mu), min(n, j + ml)
               if (c == 7) then
                  ab(ldab - ml + i - j, j) = det_val(i*7 + j*2, 1)
               else
                  ab(ldab - ml + i - j, j) = det_val(i*11 + j, 0)
               end if
            end do
         end do
         a = bits_to_dp(BITS_SNAN)
         call do_band_to_dense(n, ml, mu, ab, ldab, ndim, a, ierr)
         call write_row_dp('do_band_to_dense', cid, ierr, [n, ml, mu, ldab, ndim], empty_i, &
            pack(ab(1:ldab,1:n), .true.), empty_i, pack(a(1:ndim,1:n), .true.))
         a = bits_to_dp(BITS_SNAN)
         call band_to_dense(n, ml, mu, ab, ldab, ndim, a, ierr)
         call write_row_dp('band_to_dense', cid, ierr, [n, ml, mu, ldab, ndim], empty_i, &
            pack(ab(1:ldab,1:n), .true.), empty_i, pack(a(1:ndim,1:n), .true.))
         deallocate(a, ab)
      end do

      ! 2. do_band_to_column_sparse, band_to_column_sparse, band_to_col_sparse_with_diag,
      !    do_band_to_row_sparse, band_to_row_sparse, band_to_row_sparse_with_diag,
      !    do_chunk_band_to_row_sparse
      do c = 1, 7
         select case (c)
         case (1); n = 1; ml = 0; mu = 0; ldab = 1; nzmax = 2; diags = .true.
         case (2); n = 2; ml = 1; mu = 1; ldab = 3; nzmax = 6; diags = .false. ! ierr=-1
         case (3); n = 5; ml = 1; mu = 1; ldab = 3; nzmax = 48; diags = .false.
         case (4); n = 5; ml = 1; mu = 1; ldab = 4; nzmax = 48; diags = .true.
         case (5); n = 6; ml = 2; mu = 1; ldab = 4; nzmax = 4; diags = .false. ! col overflow ierr=j
         case (6); n = 8; ml = 1; mu = 2; ldab = 4; nzmax = 64; diags = .true. ! edge values
         case (7); n = 17; ml = 2; mu = 1; ldab = 4; nzmax = 120; diags = .false. ! multi-chunk row
         end select
         write(cid, '(A,I0)') 'bs_', c
         allocate(ab(ldab, max(1,n)), ptr(n+1), ind(max(1,nzmax)), vals(max(1,nzmax)))
         ab = 0.0_dp
         do j = 1, n
            do i = max(1, j - mu), min(n, j + ml)
               if (i == j .and. mod(j, 2) == 0) then
                  if (c == 6) then
                     ab(ldab - ml + i - j, j) = bits_to_dp(BITS_NEG0)
                  else
                     ab(ldab - ml + i - j, j) = 0.0_dp
                  end if
               else if (mod(i + j, 4) == 0) then
                  ab(ldab - ml + i - j, j) = 0.0_dp
               else if (c == 6 .and. i == 1 .and. j == 2) then
                  ab(ldab - ml + i - j, j) = bits_to_dp(BITS_QNAN)
               else if (c == 6 .and. i == 3 .and. j == 2) then
                  ab(ldab - ml + i - j, j) = bits_to_dp(BITS_PINF)
               else
                  ab(ldab - ml + i - j, j) = det_val(i*5 + j*3, 0)
               end if
            end do
         end do

         ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
         call do_band_to_column_sparse(n, ml, mu, ab, ldab, nzmax, nz, ptr, ind, vals, diags, ierr)
         call write_row_dp('do_band_to_column_sparse', cid, ierr, [n, ml, mu, ldab, nzmax, merge(1,0,diags)], &
            empty_i, pack(ab, .true.), [nz, ptr, ind(1:merge(nzmax, min(nz,nzmax), ierr>0))], &
            vals(1:merge(0, min(nz,nzmax), ierr<0)))

         ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
         call band_to_column_sparse(n, ml, mu, ab, ldab, nzmax, nz, ptr, ind, vals, ierr)
         call write_row_dp('band_to_column_sparse', cid, ierr, [n, ml, mu, ldab, nzmax], &
            empty_i, pack(ab, .true.), [nz, ptr, ind(1:merge(nzmax, min(nz,nzmax), ierr>0))], &
            vals(1:merge(0, min(nz,nzmax), ierr<0)))

         ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
         call band_to_col_sparse_with_diag(n, ml, mu, ab, ldab, nzmax, nz, ptr, ind, vals, ierr)
         call write_row_dp('band_to_col_sparse_with_diag', cid, ierr, [n, ml, mu, ldab, nzmax], &
            empty_i, pack(ab, .true.), [nz, ptr, ind(1:merge(nzmax, min(nz,nzmax), ierr>0))], &
            vals(1:merge(0, min(nz,nzmax), ierr<0)))

         ! Avoid overflow mesa_error (c==5) & upstream n<4/nzmax<4 rowptr(0) OOB (c==1) in do_band_to_row_sparse
         if (c /= 5 .and. n >= 4 .and. nzmax >= 4) then
            ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
            call do_band_to_row_sparse(n, ml, mu, ab, ldab, nzmax, nz, ptr, ind, vals, diags, ierr)
            call write_row_dp('do_band_to_row_sparse', cid, ierr, [n, ml, mu, ldab, nzmax, merge(1,0,diags)], &
               empty_i, pack(ab, .true.), [nz, ptr, ind(1:max(0,min(nz,nzmax)))], vals(1:max(0,min(nz,nzmax))))

            ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
            call band_to_row_sparse(n, ml, mu, ab, ldab, nzmax, nz, ptr, ind, vals, ierr)
            call write_row_dp('band_to_row_sparse', cid, ierr, [n, ml, mu, ldab, nzmax], &
               empty_i, pack(ab, .true.), [nz, ptr, ind(1:max(0,min(nz,nzmax)))], vals(1:max(0,min(nz,nzmax))))

            ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
            call band_to_row_sparse_with_diag(n, ml, mu, ab, ldab, nzmax, nz, ptr, ind, vals, ierr)
            call write_row_dp('band_to_row_sparse_with_diag', cid, ierr, [n, ml, mu, ldab, nzmax], &
               empty_i, pack(ab, .true.), [nz, ptr, ind(1:max(0,min(nz,nzmax)))], vals(1:max(0,min(nz,nzmax))))
         end if

         if (c == 5 .or. c == 7) then
            ptr = -1; ind = -1; vals = 0.0_dp
            nz_per_chunk = 0
            i_lo = [1, 2, 4, 6]
            if (n >= 17) then
               i_lo = [1, 5, 9, 13]; i_hi = [4, 8, 12, 17]
               nz_start = [1, 21, 41, 61]; nz_max_c = [20, 40, 60, 80]
            else
               i_lo = [1, 2, 4, 6]; i_hi = [1, 3, 5, 6]
               nz_start = [1, 2, 3, 4]; nz_max_c = [1, 2, 3, 4]
            end if
            do k = 1, 4
               call do_chunk_band_to_row_sparse(k, ldab, n, nzmax, nz_per_chunk, nz_start, nz_max_c, &
                  ml, mu, ldab - ml, diags, i_lo, i_hi, ab, ptr, ind, vals, ierr)
               write(cid, '(A,I0,A,I0)') 'chk_', c, '_', k
               call write_row_dp('do_chunk_band_to_row_sparse', cid, ierr, &
                  [k, ldab, n, nzmax, ml, mu, ldab - ml, merge(1,0,diags)], &
                  [nz_start, nz_max_c, i_lo, i_hi], pack(ab, .true.), &
                  [nz_per_chunk(k), ptr(i_lo(k):i_hi(k)), ind(nz_start(k):nz_start(k)+max(0,nz_per_chunk(k))-1)], &
                  vals(nz_start(k):nz_start(k)+max(0,nz_per_chunk(k))-1))
            end do
         end if
         deallocate(ab, ptr, ind, vals)
      end do

      ! 3. do_multiply_xa_plus_c, do_LU_factored_square_mv, do_LU_factored_square_mm, do_clip_block, do_clip_blocks
      do c = 1, 5
         select case (c)
         case (1); m = 1
         case (2); m = 2
         case (3); m = 4
         case (4); m = 5
         case (5); m = 6
         end select
         write(cid, '(A,I0)') 'sq_', c
         allocate(a(m, m), b2(m, m), cvec(m), x(m), b(m), ipiv(m))
         allocate(p_a(m*m), p_x(m), p_c(m), p_b(m))
         do j = 1, m
            x(j) = det_val(j*3 + c, merge(1, 0, c == 4))
            cvec(j) = det_val(j*5 + c, merge(1, 0, c == 4))
            do i = 1, m
               a(i,j) = det_val(i*7 + j*11 + c, merge(1, 0, c == 4 .and. i == 2))
               if (i == j) a(i,j) = a(i,j) + 4.0_dp
            end do
         end do
         p_a = reshape(a, [m*m]); p_x = x; p_c = cvec; p_b = 0.0_dp
         call do_multiply_xa(m, p_a, p_x, p_b)
         call write_row_dp('do_multiply_xa', cid, 0, [m], empty_i, [p_a, p_x], empty_i, p_b)
         p_b = 0.0_dp
         call multiply_xa(m, p_a, p_x, p_b)
         call write_row_dp('multiply_xa', cid, 0, [m], empty_i, [p_a, p_x], empty_i, p_b)
         p_b = 0.0_dp
         call do_multiply_xa_plus_c(m, p_a, p_x, p_c, p_b)
         call write_row_dp('do_multiply_xa_plus_c', cid, 0, [m], empty_i, [p_a, p_x, p_c], empty_i, p_b)

         ! LU factor a with my_getf2 then test do_LU_factored_square_mv and mm
         b2 = a
         if (c == 4) b2(2, 2) = 1.0_dp ! make finite well-conditioned for 4-case comparison, keep edge in x/B
         do j = 1, m
            do i = 1, m
               if (i == j) then
                  b2(i,j) = 3.0_dp + 0.1_dp * dble(i)
               else
                  b2(i,j) = det_val(i*3 + j*5 + c, 0)
               end if
            end do
         end do
         if (m >= 2) then
            ! force row swap
            b2(1,1) = 0.25_dp
            b2(m,1) = 7.5_dp
         end if
         call dgetrf(m, m, b2, m, ipiv, ierr)
         call do_LU_factored_square_mv(m, b2, x, ipiv, b)
         call write_row_dp('do_LU_factored_square_mv', cid, 0, [m], ipiv, [pack(b2,.true.), x], empty_i, b)

         allocate(lblk(m,m))
         do j = 1, m
            do i = 1, m
               lblk(i,j) = det_val(i*13 + j*2 + c, merge(1, 0, c == 4))
            end do
         end do
         a = 0.0_dp
         call do_LU_factored_square_mm(m, b2, lblk, ipiv, a)
         call write_row_dp('do_LU_factored_square_mm', cid, 0, [m], ipiv, [pack(b2,.true.), pack(lblk,.true.)], &
            empty_i, pack(a,.true.))

         ! Clip block & clip blocks around 1d-16, -0.0, NaN
         clip_lim = 1.0e-16_dp
         allocate(dblk(m,m), ublk(m,m))
         do j = 1, m
            do i = 1, m
               select case (mod(i*3 + j + c, 6))
               case (0); dblk(i,j) = 0.5e-16_dp
               case (1); dblk(i,j) = -0.99e-16_dp
               case (2); dblk(i,j) = 1.0e-16_dp
               case (3); dblk(i,j) = bits_to_dp(BITS_NEG0)
               case (4); dblk(i,j) = bits_to_dp(BITS_QNAN)
               case default; dblk(i,j) = -2.5_dp
               end select
               lblk(i,j) = 0.25_dp * dblk(i,j)
               ublk(i,j) = -1.5_dp * dblk(i,j)
            end do
         end do
         a = dblk
         call do_clip_block(m, clip_lim, a, dmat_nnz)
         call write_row_dp('do_clip_block', cid, 0, [m], empty_i, [clip_lim, pack(dblk,.true.)], &
            [dmat_nnz], pack(a,.true.))

         a = dblk; b2 = lblk
         call do_clip_blocks(m, clip_lim, b2, a, ublk, dmat_nnz, total_nnz)
         call write_row_dp('do_clip_blocks', cid, 0, [m], empty_i, &
            [clip_lim, pack(lblk,.true.), pack(dblk,.true.), pack(ublk,.true.)], &
            [dmat_nnz, total_nnz], [pack(b2,.true.), pack(a,.true.), pack(ublk,.true.)])

         deallocate(a, b2, cvec, x, b, ipiv, p_a, p_x, p_c, p_b, lblk, dblk, ublk)
      end do
   end subroutine emit_band_dense_and_ops

   subroutine emit_sparse_conversions()
      integer :: c, n, ndim, ml, mu, ldab, nzmax, nz, ierr, i, j, ifmt
      real(dp), allocatable :: a(:,:), ab(:,:), vals(:), a_in(:,:)
      real(qp), allocatable :: qvals(:)
      integer, allocatable :: ptr(:), ind(:)
      character(len=32) :: cid
      integer :: empty_i(0)

      do c = 1, 6
         select case (c)
         case (1); n = 0; ndim = 0; ml = 0; mu = 0; ldab = 1; nzmax = 0
         case (2); n = 1; ndim = 1; ml = 0; mu = 0; ldab = 1; nzmax = 2
         case (3); n = 2; ndim = 2; ml = 1; mu = 1; ldab = 3; nzmax = 4
         case (4); n = 4; ndim = 4; ml = 1; mu = 1; ldab = 3; nzmax = 20
         case (5); n = 4; ndim = 6; ml = 1; mu = 2; ldab = 5; nzmax = 20 ! padded ndim & edge vals
         case (6); n = 4; ndim = 4; ml = 1; mu = 1; ldab = 3; nzmax = 3  ! nzmax overflow!
         end select
         write(cid, '(A,I0)') 'sp_', c
         allocate(a(max(1,ndim), max(1,n)), a_in(max(1,ndim), max(1,n)), ab(ldab, max(1,n)))
         allocate(ptr(n+1), ind(max(1,nzmax)), vals(max(1,nzmax)), qvals(max(1,nzmax)))
         a_in = 0.0_dp
         do j = 1, n
            do i = 1, n
               if (i == j .and. mod(i, 2) == 0) then
                  a_in(i,j) = merge(bits_to_dp(BITS_NEG0), 0.0_dp, c == 5)
               else if (abs(i - j) <= 1 .or. (i == 1 .and. j == n)) then
                  a_in(i,j) = det_val(i*5 + j*7 + c, merge(1, 0, c == 5 .and. i == 2 .and. j == 3))
               end if
            end do
         end do
         if (c == 5) then
            a_in(1,1) = bits_to_dp(BITS_PINF)
            a_in(2,1) = bits_to_dp(BITS_QNAN)
            a_in(3,3) = bits_to_dp(BITS_SUBN)
         end if

         ! Col 0-based dp & qp
         ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
         call do_dense_to_col_sparse_0_based(n, ndim, a_in, nzmax, nz, ptr, ind, vals, .false., ierr)
         call write_row_dp('do_dense_to_col_sparse_0_based', cid, ierr, [n, ndim, nzmax, 0], &
            empty_i, pack(a_in(1:ndim,1:n), .true.), [nz, ptr(1:merge(ierr, n+1, ierr>0)), ind(1:min(nz,nzmax))], &
            vals(1:min(nz,nzmax)))

         ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
         call dense_to_col_0_based(n, ndim, a_in, nzmax, nz, ptr, ind, vals, ierr)
         call write_row_dp('dense_to_col_0_based', cid, ierr, [n, ndim, nzmax], &
            empty_i, pack(a_in(1:ndim,1:n), .true.), [nz, ptr(1:merge(ierr, n+1, ierr>0)), ind(1:min(nz,nzmax))], &
            vals(1:min(nz,nzmax)))

         ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
         call dense_to_col_with_diag_0_based(n, ndim, a_in, nzmax, nz, ptr, ind, vals, ierr)
         call write_row_dp('dense_to_col_with_diag_0_based', cid, ierr, [n, ndim, nzmax], &
            empty_i, pack(a_in(1:ndim,1:n), .true.), [nz, ptr(1:merge(ierr, n+1, ierr>0)), ind(1:min(nz,nzmax))], &
            vals(1:min(nz,nzmax)))

         ! Quad precision 0-based col sparse
         ptr = -1; ind = -1; qvals = 0.0_qp; nz = 0
         call do_dense_to_col_sparse_0_based_qp(n, ndim, a_in, nzmax, nz, ptr, ind, qvals, .true., ierr)
         call write_row_qp('do_dense_to_col_sparse_0_based_qp', cid, ierr, [n, ndim, nzmax, 1], &
            empty_i, pack(a_in(1:ndim,1:n), .true.), [nz, ptr(1:merge(ierr, n+1, ierr>0)), ind(1:min(nz,nzmax))], &
            qvals(1:min(nz,nzmax)))

         ptr = -1; ind = -1; qvals = 0.0_qp; nz = 0
         call dense_to_col_with_diag_0_based_qp(n, ndim, a_in, nzmax, nz, ptr, ind, qvals, ierr)
         call write_row_qp('dense_to_col_with_diag_0_based_qp', cid, ierr, [n, ndim, nzmax], &
            empty_i, pack(a_in(1:ndim,1:n), .true.), [nz, ptr(1:merge(ierr, n+1, ierr>0)), ind(1:min(nz,nzmax))], &
            qvals(1:min(nz,nzmax)))

         ! Col 1-based
         ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
         call do_dense_to_column_sparse(n, ndim, a_in, nzmax, nz, ptr, ind, vals, .false., ierr)
         call write_row_dp('do_dense_to_column_sparse', cid, ierr, [n, ndim, nzmax, 0], &
            empty_i, pack(a_in(1:ndim,1:n), .true.), [nz, ptr(1:merge(ierr, n+1, ierr>0)), ind(1:min(nz,nzmax))], &
            vals(1:min(nz,nzmax)))

         ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
         call dense_to_col_sparse_with_diag(n, ndim, a_in, nzmax, nz, ptr, ind, vals, ierr)
         call write_row_dp('dense_to_col_sparse_with_diag', cid, ierr, [n, ndim, nzmax], &
            empty_i, pack(a_in(1:ndim,1:n), .true.), [nz, ptr(1:merge(ierr, n+1, ierr>0)), ind(1:min(nz,nzmax))], &
            vals(1:min(nz,nzmax)))

         ! Row 1-based & 0-based
         ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
         call do_dense_to_row_sparse(n, ndim, a_in, nzmax, nz, ptr, ind, vals, .false., ierr)
         call write_row_dp('do_dense_to_row_sparse', cid, ierr, [n, ndim, nzmax, 0], &
            empty_i, pack(a_in(1:ndim,1:n), .true.), [nz, ptr(1:merge(ierr, n+1, ierr>0)), ind(1:min(nz,nzmax))], &
            vals(1:min(nz,nzmax)))

         ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
         call dense_to_row_sparse(n, ndim, a_in, nzmax, nz, ptr, ind, vals, ierr)
         call write_row_dp('dense_to_row_sparse', cid, ierr, [n, ndim, nzmax], &
            empty_i, pack(a_in(1:ndim,1:n), .true.), [nz, ptr(1:merge(ierr, n+1, ierr>0)), ind(1:min(nz,nzmax))], &
            vals(1:min(nz,nzmax)))

         ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
         call dense_to_row_sparse_with_diag(n, ndim, a_in, nzmax, nz, ptr, ind, vals, ierr)
         call write_row_dp('dense_to_row_sparse_with_diag', cid, ierr, [n, ndim, nzmax], &
            empty_i, pack(a_in(1:ndim,1:n), .true.), [nz, ptr(1:merge(ierr, n+1, ierr>0)), ind(1:min(nz,nzmax))], &
            vals(1:min(nz,nzmax)))

         ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
         call do_dense_to_row_sparse_0_based(n, ndim, a_in, nzmax, nz, ptr, ind, vals, .false., ierr)
         call write_row_dp('do_dense_to_row_sparse_0_based', cid, ierr, [n, ndim, nzmax, 0], &
            empty_i, pack(a_in(1:ndim,1:n), .true.), [nz, ptr(1:merge(ierr, n+1, ierr>0)), ind(1:min(nz,nzmax))], &
            vals(1:min(nz,nzmax)))

         ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
         call dense_to_row_0_based(n, ndim, a_in, nzmax, nz, ptr, ind, vals, ierr)
         call write_row_dp('dense_to_row_0_based', cid, ierr, [n, ndim, nzmax], &
            empty_i, pack(a_in(1:ndim,1:n), .true.), [nz, ptr(1:merge(ierr, n+1, ierr>0)), ind(1:min(nz,nzmax))], &
            vals(1:min(nz,nzmax)))

         ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
         call dense_to_row_with_diag_0_based(n, ndim, a_in, nzmax, nz, ptr, ind, vals, ierr)
         call write_row_dp('dense_to_row_with_diag_0_based', cid, ierr, [n, ndim, nzmax], &
            empty_i, pack(a_in(1:ndim,1:n), .true.), [nz, ptr(1:merge(ierr, n+1, ierr>0)), ind(1:min(nz,nzmax))], &
            vals(1:min(nz,nzmax)))

         if (c == 4 .or. c == 5) then
            do ifmt = 0, 3
               ptr = -1; ind = -1; vals = 0.0_dp; nz = 0
               call dense_to_sparse_with_diag(ifmt, n, ndim, a_in, nzmax, nz, ptr, ind, vals, ierr)
               write(cid, '(A,I0,A,I0)') 'sp_', c, '_f', ifmt
               call write_row_dp('dense_to_sparse_with_diag', cid, ierr, [ifmt, n, ndim, nzmax], &
                  empty_i, pack(a_in(1:ndim,1:n), .true.), &
                  [nz, ptr(1:merge(0, n+1, ierr<0)), ind(1:merge(0, min(nz,nzmax), ierr<0))], &
                  vals(1:merge(0, min(nz,nzmax), ierr<0)))
            end do
            write(cid, '(A,I0)') 'sp_', c
         end if

         ! Inverse conversions (only when nz fit!)
         if (c /= 6) then
            ! 1-based CSC -> dense & band
            call dense_to_col_sparse_with_diag(n, ndim, a_in, nzmax, nz, ptr, ind, vals, ierr)
            a = bits_to_dp(BITS_SNAN)
            call do_column_sparse_to_dense(n, ndim, a, nz, ptr, ind, vals, ierr)
            call write_row_dp('do_column_sparse_to_dense', cid, ierr, [n, ndim, nz], &
               [ptr, ind(1:nz)], vals(1:nz), empty_i, pack(a(1:ndim,1:n), .true.))
            a = bits_to_dp(BITS_SNAN)
            call column_sparse_to_dense(n, ndim, a, nz, ptr, ind, vals, ierr)
            call write_row_dp('column_sparse_to_dense', cid, ierr, [n, ndim, nz], &
               [ptr, ind(1:nz)], vals(1:nz), empty_i, pack(a(1:ndim,1:n), .true.))

            ab = bits_to_dp(BITS_SNAN)
            call do_column_sparse_to_band(n, ml, mu, ab, ldab, nz, ptr, ind, vals, ierr)
            call write_row_dp('do_column_sparse_to_band', cid, ierr, [n, ml, mu, ldab, nz], &
               [ptr, ind(1:nz)], vals(1:nz), empty_i, pack(ab(1:ldab,1:n), .true.))
            ab = bits_to_dp(BITS_SNAN)
            call column_sparse_to_band(n, ml, mu, ab, ldab, nz, ptr, ind, vals, ierr)
            call write_row_dp('column_sparse_to_band', cid, ierr, [n, ml, mu, ldab, nz], &
               [ptr, ind(1:nz)], vals(1:nz), empty_i, pack(ab(1:ldab,1:n), .true.))

            ! 0-based CSC -> dense
            call dense_to_col_with_diag_0_based(n, ndim, a_in, nzmax, nz, ptr, ind, vals, ierr)
            a = bits_to_dp(BITS_SNAN)
            call do_col_sparse_0_based_to_dense(n, ndim, a, nz, ptr, ind, vals, ierr)
            call write_row_dp('do_col_sparse_0_based_to_dense', cid, ierr, [n, ndim, nz], &
               [ptr, ind(1:nz)], vals(1:nz), empty_i, pack(a(1:ndim,1:n), .true.))
            a = bits_to_dp(BITS_SNAN)
            call col_sparse_0_based_to_dense(n, ndim, a, nz, ptr, ind, vals, ierr)
            call write_row_dp('col_sparse_0_based_to_dense', cid, ierr, [n, ndim, nz], &
               [ptr, ind(1:nz)], vals(1:nz), empty_i, pack(a(1:ndim,1:n), .true.))

            ! 1-based CSR -> dense & band
            call dense_to_row_sparse_with_diag(n, ndim, a_in, nzmax, nz, ptr, ind, vals, ierr)
            a = bits_to_dp(BITS_SNAN)
            call do_row_sparse_to_dense(n, ndim, a, nz, ptr, ind, vals, ierr)
            call write_row_dp('do_row_sparse_to_dense', cid, ierr, [n, ndim, nz], &
               [ptr, ind(1:nz)], vals(1:nz), empty_i, pack(a(1:ndim,1:n), .true.))
            ab = bits_to_dp(BITS_SNAN)
            call do_row_sparse_to_band(n, ml, mu, ab, ldab, nz, ptr, ind, vals, ierr)
            call write_row_dp('do_row_sparse_to_band', cid, ierr, [n, ml, mu, ldab, nz], &
               [ptr, ind(1:nz)], vals(1:nz), empty_i, pack(ab(1:ldab,1:n), .true.))
         end if

         ! Clear out-of-band (1, n) for clean in-band sparse->band check on sp_4/sp_5
         if (c == 4 .or. c == 5) then
            a_in(1, n) = 0.0_dp
            call dense_to_col_sparse_with_diag(n, ndim, a_in, nzmax, nz, ptr, ind, vals, ierr)
            ab = bits_to_dp(BITS_SNAN)
            call do_column_sparse_to_band(n, ml, mu, ab, ldab, nz, ptr, ind, vals, ierr)
            call write_row_dp('do_column_sparse_to_band', trim(cid)//'_inband', ierr, [n, ml, mu, ldab, nz], &
               [ptr, ind(1:nz)], vals(1:nz), empty_i, pack(ab(1:ldab,1:n), .true.))
            ab = bits_to_dp(BITS_SNAN)
            call column_sparse_to_band(n, ml, mu, ab, ldab, nz, ptr, ind, vals, ierr)
            call write_row_dp('column_sparse_to_band', trim(cid)//'_inband', ierr, [n, ml, mu, ldab, nz], &
               [ptr, ind(1:nz)], vals(1:nz), empty_i, pack(ab(1:ldab,1:n), .true.))
            call dense_to_row_sparse_with_diag(n, ndim, a_in, nzmax, nz, ptr, ind, vals, ierr)
            ab = bits_to_dp(BITS_SNAN)
            call do_row_sparse_to_band(n, ml, mu, ab, ldab, nz, ptr, ind, vals, ierr)
            call write_row_dp('do_row_sparse_to_band', trim(cid)//'_inband', ierr, [n, ml, mu, ldab, nz], &
               [ptr, ind(1:nz)], vals(1:nz), empty_i, pack(ab(1:ldab,1:n), .true.))
         end if

         deallocate(a, a_in, ab, ptr, ind, vals, qvals)
      end do
   end subroutine emit_sparse_conversions

   subroutine emit_find_loc_cases()
      integer :: n, nz, k, ierr, c, ifmt, row, col, hint
      integer, allocatable :: ptr(:), ind(:)
      real(dp) :: empty_r(0)
      character(len=32) :: cid

      n = 4
      ! Sorted 1-based pattern with duplicates and empty range (start > end at col 3)
      allocate(ptr(n+1), ind(7))
      ptr = [1, 4, 6, 5, 8]  ! col/row 1: 1..3, 2: 4..5, 3: 6..4 (start>end!), 4: 5..7
      ind = [1, 3, 3, 2, 4, 1, 4]
      nz = 7

      do c = 1, 7
         select case (c)
         case (1); row = 3; col = 1; hint = 0  ! first of duplicate with hint=0
         case (2); row = 3; col = 1; hint = 2  ! hint=2 probes k=3 (matches second duplicate!)
         case (3); row = 0; col = 1; hint = 0  ! inner == 0 -> ierr=-1
         case (4); row = 5; col = 1; hint = 0  ! inner > n -> ierr=-1
         case (5); row = 2; col = 3; hint = 1  ! start > end empty range -> ierr=-1
         case (6); row = 4; col = 4; hint = -1 ! negative hint skipped -> finds k=7
         case (7); row = 2; col = 2; hint = 0  ! finds k=4
         end select
         write(cid, '(A,I0)') 'fl1_', c
         call find_loc_in_column_sparse(n, nz, ptr, ind, row, col, hint, k, ierr)
         call write_row_dp('find_loc_in_column_sparse', cid, ierr, [n, nz, row, col, hint], [ptr, ind], empty_r, [k], empty_r)

         ! Row version: outer=row, inner=col
         call find_loc_in_row_sparse(n, nz, ptr, ind, col, row, hint, k, ierr)
         call write_row_dp('find_loc_in_row_sparse', cid, ierr, [n, nz, col, row, hint], [ptr, ind], empty_r, [k], empty_r)

         do ifmt = 0, 1
            if (ifmt == compressed_column_sparse) then
               call find_loc_in_sparse(ifmt, n, nz, ptr, ind, row, col, hint, k, ierr)
               write(cid, '(A,I0,A,I0)') 'fls_', ifmt, '_', c
               call write_row_dp('find_loc_in_sparse', cid, ierr, [ifmt, n, nz, row, col, hint], &
                  [ptr, ind], empty_r, [k], empty_r)
            else
               call find_loc_in_sparse(ifmt, n, nz, ptr, ind, col, row, hint, k, ierr)
               write(cid, '(A,I0,A,I0)') 'fls_', ifmt, '_', c
               call write_row_dp('find_loc_in_sparse', cid, ierr, [ifmt, n, nz, col, row, hint], &
                  [ptr, ind], empty_r, [k], empty_r)
            end if
         end do
      end do
      deallocate(ptr, ind)

      ! 0-based row (safe across all 0..n-1)
      allocate(ptr(n+1), ind(6))
      ptr = [0, 3, 4, 3, 6] ! row0 0: 0..2, row0 1: 3..3, row0 2: start=4>end=2 -> ierr=-1, row0 3: 3..5
      ind = [0, 2, 2, 1, 0, 3]
      nz = 6
      do c = 1, 6
         select case (c)
         case (1); row = 0; col = 2; hint = 0 ! hint=0 MUST NOT probe ind(1)!
         case (2); row = 0; col = 2; hint = 1 ! hint=1 -> probes k=2 -> returns k=2!
         case (3); row = 0; col = 4; hint = 0 ! inner_0 >= n -> ierr=-1
         case (4); row = 2; col = 1; hint = 0 ! start > end -> ierr=-1
         case (5); row = 3; col = 3; hint = -1
         case (6); row = 1; col = 1; hint = 0
         end select
         write(cid, '(A,I0)') 'fl0r_', c
         call find_loc_in_row_0_based(n, nz, ptr, ind, row, col, hint, k, ierr)
         call write_row_dp('find_loc_in_row_0_based', cid, ierr, [n, nz, row, col, hint], [ptr, ind], empty_r, [k], empty_r)
         call find_loc_in_sparse(compressed_row_sparse_0_based, n, nz, ptr, ind, row, col, hint, k, ierr)
         call write_row_dp('find_loc_in_sparse', cid, ierr, [compressed_row_sparse_0_based, n, nz, row, col, hint], &
            [ptr, ind], empty_r, [k], empty_r)
      end do

      ! Safe interior 0-based col cases where colptr(j)>=1 and colptr(j+1)<nz
      ptr = [0, 1, 4, 4, 6]
      ind = [0, 0, 1, 2, 1, 3]
      call find_loc_in_column_0_based(n, nz, ptr, ind, 1, 1, 0, k, ierr)
      call write_row_dp('find_loc_in_column_0_based', 'fl0c_1', ierr, [n, nz, 1, 1, 0], [ptr, ind], empty_r, [k], empty_r)
      call find_loc_in_column_0_based(n, nz, ptr, ind, 2, 1, 2, k, ierr)
      call write_row_dp('find_loc_in_column_0_based', 'fl0c_2', ierr, [n, nz, 2, 1, 2], [ptr, ind], empty_r, [k], empty_r)
      deallocate(ptr, ind)
   end subroutine emit_find_loc_cases

   subroutine emit_precond_and_dgbsvx()
      integer :: c, n, kl, ku, nb, nvar, nblocks, i, j, k, ierr
      real(dp), allocatable :: bands(:,:), pc_band(:), x(:), b(:)
      real(dp), allocatable :: ublk(:,:,:), lblk(:,:,:), dblk(:,:,:), ublk_pad(:,:,:), lblk_pad(:,:,:), r_pc(:,:), l_pc(:,:), x_blk(:,:), b_blk(:,:)
      real(dp) :: rcond
      character(len=32) :: cid
      integer :: empty_i(0)

      ! 1. compute_band_preconditioner
      do c = 1, 5
         select case (c)
         case (1); n = 0; ku = 1; kl = 1
         case (2); n = 1; ku = 0; kl = 0
         case (3); n = 5; ku = 1; kl = 1
         case (4); n = 6; ku = 2; kl = 1 ! all-zero rows & edge NaN/-0.0/Inf
         case (5); n = 4; ku = 0; kl = 1
         end select
         nb = ku + kl + 1
         write(cid, '(A,I0)') 'bpc_', c
         allocate(bands(nb, max(1,n)), pc_band(max(1,n)))
         bands = 0.0_dp
         do j = 1, n
            do i = 1, nb
               bands(i, j) = det_val(i*7 + j*13 + c, merge(1, 0, c == 4))
            end do
         end do
         if (c == 4) bands(:, 3) = 0.0_dp
         pc_band = bits_to_dp(BITS_SNAN)
         call compute_band_preconditioner(n, ku, kl, bands, pc_band)
         call write_row_dp('compute_band_preconditioner', cid, 0, [n, ku, kl], empty_i, &
            pack(bands(1:nb,1:n), .true.), empty_i, pc_band(1:n))
         deallocate(bands, pc_band)
      end do

      ! 2. compute_block_preconditioner & compute_block_left_preconditioner
      do c = 1, 4
         select case (c)
         case (1); nblocks = 0; nvar = 2
         case (2); nblocks = 2; nvar = 0
         case (3); nblocks = 3; nvar = 3 ! 3-partial-sum non-assoc + edge
         case (4); nblocks = 3; nvar = 2 ! zero/neg-zero right_pc + Inf + NaN
         end select
         write(cid, '(A,I0)') 'blkpc_', c
         allocate(ublk(max(1,nvar), max(1,nvar), max(1,nblocks-1)))
         allocate(lblk(max(1,nvar), max(1,nvar), max(1,nblocks-1)))
         allocate(dblk(max(1,nvar), max(1,nvar), max(1,nblocks)))
         allocate(r_pc(max(1,nvar), max(1,nblocks)), l_pc(max(1,nvar), max(1,nblocks)))
         ublk = 0.0_dp; lblk = 0.0_dp; dblk = 0.0_dp
         do k = 1, nblocks
            do j = 1, nvar
               do i = 1, nvar
                  dblk(i,j,k) = det_val(i*3 + j*5 + k*11 + c, merge(1, 0, c == 4))
                  if (k < nblocks) then
                     ublk(i,j,k) = det_val(i*7 + j*2 + k*13 + c, 0)
                     lblk(i,j,k) = det_val(i*11 + j*3 + k*7 + c, 0)
                  end if
               end do
            end do
         end do
         r_pc = bits_to_dp(BITS_SNAN)
         call compute_block_preconditioner( &
            ublk(1:nvar,1:nvar,1:max(0,nblocks-1)), &
            lblk(1:nvar,1:nvar,1:max(0,nblocks-1)), &
            dblk(1:nvar,1:nvar,1:nblocks), nblocks, nvar, r_pc(1:nvar,1:nblocks))
         call write_row_dp('compute_block_preconditioner', cid, 0, [nblocks, nvar], empty_i, &
            [pack(ublk(1:nvar,1:nvar,1:max(0,nblocks-1)),.true.), &
             pack(lblk(1:nvar,1:nvar,1:max(0,nblocks-1)),.true.), &
             pack(dblk(1:nvar,1:nvar,1:nblocks),.true.)], &
            empty_i, pack(r_pc(1:nvar,1:nblocks),.true.))

         if (c == 4) then
            r_pc(1, 1) = 0.0_dp
            r_pc(2, 2) = bits_to_dp(BITS_NEG0)
            r_pc(1, 3) = bits_to_dp(BITS_PINF)
         end if
         l_pc = bits_to_dp(BITS_SNAN)
         call compute_block_left_preconditioner( &
            ublk(1:nvar,1:nvar,1:max(0,nblocks-1)), &
            lblk(1:nvar,1:nvar,1:max(0,nblocks-1)), &
            dblk(1:nvar,1:nvar,1:nblocks), nblocks, nvar, r_pc(1:nvar,1:nblocks), l_pc(1:nvar,1:nblocks))
         call write_row_dp('compute_block_left_preconditioner', cid, 0, [nblocks, nvar], empty_i, &
            [pack(ublk(1:nvar,1:nvar,1:max(0,nblocks-1)),.true.), &
             pack(lblk(1:nvar,1:nvar,1:max(0,nblocks-1)),.true.), &
             pack(dblk(1:nvar,1:nvar,1:nblocks),.true.), &
             pack(r_pc(1:nvar,1:nblocks),.true.)], &
            empty_i, pack(l_pc(1:nvar,1:nblocks),.true.))
         deallocate(ublk, lblk, dblk, r_pc, l_pc)
      end do

      ! 3. DGBSVX_banded_wrapper, DGBSVX_banded, DGBSVX_banded_pc (kl = 0, 1 only per #695)
      do c = 1, 3
         select case (c)
         case (1); n = 4; ku = 1; kl = 0
         case (2); n = 5; ku = 2; kl = 1
         case (3); n = 6; ku = 1; kl = 1
         end select
         nb = ku + kl + 1
         write(cid, '(A,I0)') 'dgb_b_', c
         allocate(bands(nb, n), x(n), b(n), pc_band(n))
         bands = 0.0_dp
         do i = 1, n
            bands(ku + 1, i) = 4.5_dp + 0.5_dp * dble(i)
            if (ku >= 1 .and. i <= n - 1) bands(ku, i) = -0.75_dp * det_val(i, 0)
            if (ku >= 2 .and. i <= n - 2) bands(1, i) = 0.25_dp
            if (kl >= 1 .and. i <= n - 1) bands(ku + 2, i) = 1.25_dp + 0.1_dp * dble(i)
            b(i) = 1.0_dp + 0.5_dp * dble(i)
         end do
         if (c == 3) bands(ku + 1, 1) = 0.05_dp ! force pivoting
         x = 0.0_dp; pc_band = 0.0_dp
         call DGBSVX_banded_wrapper(n, ku, kl, bands, x, b, pc_band, ierr)
         call write_row_dp('DGBSVX_banded_wrapper', cid, ierr, [n, ku, kl], empty_i, [pack(bands,.true.), b], &
            empty_i, [x, pc_band])

         x = 0.0_dp; pc_band = 0.0_dp
         call DGBSVX_banded_pc(n, ku, kl, bands, x, b, pc_band, ierr)
         call write_row_dp('DGBSVX_banded_pc', cid, ierr, [n, ku, kl], empty_i, [pack(bands,.true.), b], &
            empty_i, [x, pc_band])

         x = 0.0_dp
         call DGBSVX_banded(n, ku, kl, bands, x, b, ierr)
         call write_row_dp('DGBSVX_banded', cid, ierr, [n, ku, kl], empty_i, [pack(bands,.true.), b], &
            empty_i, x)
         deallocate(bands, x, b, pc_band)
      end do

      ! 4. DGBSVX_tridiagonal_wrapper / DGBSVX_block_tridiagonal{_pc,_padded} (well-cond + pivoted)
      do c = 1, 2
         nblocks = 2 + c; nvar = 1 + c
         write(cid, '(A,I0)') 'dgb_t_', c
         allocate(ublk(nvar,nvar,nblocks-1), lblk(nvar,nvar,nblocks-1), dblk(nvar,nvar,nblocks))
         allocate(r_pc(nvar,nblocks), x_blk(nvar,nblocks), b_blk(nvar,nblocks))
         do k = 1, nblocks
            do j = 1, nvar
               b_blk(j,k) = 1.0_dp + 0.25_dp * dble(j + k)
               do i = 1, nvar
                  if (i == j) then
                     dblk(i,j,k) = 6.0_dp + 0.3_dp * dble(i + k)
                  else
                     dblk(i,j,k) = 0.25_dp * det_val(i*3+j+k, 0)
                  end if
                  if (k < nblocks) then
                     ublk(i,j,k) = 0.125_dp * det_val(i*5+j+k, 0)
                     lblk(i,j,k) = 0.125_dp * det_val(i*7+j+k, 0)
                  end if
               end do
            end do
         end do
         x_blk = 0.0_dp; r_pc = 0.0_dp
         call DGBSVX_tridiagonal_wrapper(ublk, lblk, dblk, r_pc, x_blk, b_blk, nblocks, nvar, rcond, ierr)
         call write_row_dp('DGBSVX_tridiagonal_wrapper', cid, ierr, [nblocks, nvar], empty_i, &
            [pack(ublk,.true.), pack(lblk,.true.), pack(dblk,.true.), pack(b_blk,.true.)], &
            empty_i, [pack(x_blk,.true.), pack(r_pc,.true.), rcond])

         x_blk = 0.0_dp
         call DGBSVX_block_tridiagonal(ublk, lblk, dblk, x_blk, b_blk, nblocks, nvar, ierr)
         call write_row_dp('DGBSVX_block_tridiagonal', cid, ierr, [nblocks, nvar], empty_i, &
            [pack(ublk,.true.), pack(lblk,.true.), pack(dblk,.true.), pack(b_blk,.true.)], &
            empty_i, pack(x_blk,.true.))

         x_blk = 0.0_dp; r_pc = 0.0_dp
         call DGBSVX_block_tridiagonal_pc(ublk, lblk, dblk, r_pc, x_blk, b_blk, nblocks, nvar, ierr)
         call write_row_dp('DGBSVX_block_tridiagonal_pc', cid, ierr, [nblocks, nvar], empty_i, &
            [pack(ublk,.true.), pack(lblk,.true.), pack(dblk,.true.), pack(b_blk,.true.)], &
            empty_i, [pack(x_blk,.true.), pack(r_pc,.true.)])

         x_blk = 0.0_dp
         allocate(ublk_pad(nvar, nvar, nblocks), lblk_pad(nvar, nvar, nblocks))
         ublk_pad = 0.0_dp; lblk_pad = 0.0_dp
         ublk_pad(:,:,1:nblocks-1) = ublk
         lblk_pad(:,:,2:nblocks) = lblk
         call DGBSVX_block_tridiagonal_padded(ublk_pad, lblk_pad, dblk, x_blk, b_blk, nblocks, nvar, rcond, ierr)
         call write_row_dp('DGBSVX_block_tridiagonal_padded', cid, ierr, [nblocks, nvar], empty_i, &
            [pack(ublk,.true.), pack(lblk,.true.), pack(dblk,.true.), pack(b_blk,.true.)], &
            empty_i, [pack(x_blk,.true.), rcond])
         deallocate(ublk, lblk, dblk, ublk_pad, lblk_pad, r_pc, x_blk, b_blk)
      end do
   end subroutine emit_precond_and_dgbsvx

   subroutine emit_block_mv_io_opts()
      integer :: c, nvar, nz, i, j, k, ierr, iu, nnz, opt_out
      real(dp), allocatable, target :: lblk(:,:,:), dblk(:,:,:), ublk(:,:,:), b(:,:), prod(:,:)
      real(dp), allocatable, target :: l1(:), d1(:), u1(:), x1(:), b1(:), p_a(:,:)
      real(dp), pointer :: p_l3(:,:,:), p_d3(:,:,:), p_u3(:,:,:), p_b2(:,:), p_pr2(:,:)
      real(dp), pointer :: p_l1(:), p_d1(:), p_u1(:), p_x1(:), p_b1(:), p_r1(:), p_pr1(:)
      integer, allocatable :: ipiv(:,:), colptr(:), rowind(:)
      real(dp), allocatable :: vals(:)
      character(len=:), allocatable :: txt, txt2
      character(len=64) :: opt_str
      character(len=32) :: cid
      integer :: empty_i(0)
      real(dp) :: empty_r(0)
      real(dp), pointer :: rd_l(:), rd_d(:), rd_u(:), rd_vals(:)
      integer, pointer :: rd_colptr(:), rd_rowind(:)
      integer :: rd_nrow, rd_ncol, rd_nnz, rd_nvar, rd_nz

      ! 1. block_dble_mv, do_block_dble_mv, do_LU_factored_block_dble_mv, do_block_multiply_xa, block_multiply_xa
      do c = 1, 5
         select case (c)
         case (1); nvar = 0; nz = 3
         case (2); nvar = 3; nz = 0
         case (3); nvar = 3; nz = 3
         case (4); nvar = 4; nz = 3 ! b has zeros paired with NaN/Inf in blocks!
         case (5); nvar = 2; nz = 4
         end select
         write(cid, '(A,I0)') 'bmv_', c
         allocate(lblk(max(1,nvar), max(1,nvar), max(1,nz)))
         allocate(dblk(max(1,nvar), max(1,nvar), max(1,nz)))
         allocate(ublk(max(1,nvar), max(1,nvar), max(1,nz)))
         allocate(b(max(1,nvar), max(1,nz)), prod(max(1,nvar), max(1,nz)))
         allocate(ipiv(max(1,nvar), max(1,nz)))
         lblk = 0.0_dp; dblk = 0.0_dp; ublk = 0.0_dp; b = 0.0_dp; ipiv = 1
         do k = 1, nz
            do j = 1, nvar
               if (c == 4 .and. j == 2) then
                  b(j,k) = 0.0_dp
               else if (c == 4 .and. j == 3) then
                  b(j,k) = bits_to_dp(BITS_NEG0)
               else
                  b(j,k) = det_val(j*5 + k*3 + c, 0)
               end if
               do i = 1, nvar
                  dblk(i,j,k) = merge(3.0_dp, det_val(i*3 + j*7 + k + c, 0), i == j)
                  lblk(i,j,k) = det_val(i*5 + j*11 + k*2 + c, merge(1, 0, c == 4 .and. j == 2))
                  ublk(i,j,k) = det_val(i*7 + j*3 + k*5 + c, merge(1, 0, c == 4 .and. j == 3))
               end do
            end do
         end do

         if (nvar > 0 .and. nz > 0) then
            p_l3 => lblk(1:nvar,1:nvar,1:nz); p_d3 => dblk(1:nvar,1:nvar,1:nz); p_u3 => ublk(1:nvar,1:nvar,1:nz)
            p_b2 => b(1:nvar,1:nz); p_pr2 => prod(1:nvar,1:nz)
         else
            p_l3 => lblk(1:0,1:0,1:0); p_d3 => dblk(1:0,1:0,1:0); p_u3 => ublk(1:0,1:0,1:0)
            p_b2 => b(1:0,1:0); p_pr2 => prod(1:0,1:0)
         end if

         prod = bits_to_dp(BITS_SNAN)
         call do_block_dble_mv(nvar, nz, p_l3, p_d3, p_u3, p_b2, p_pr2)
         call write_row_dp('do_block_dble_mv', cid, 0, [nvar, nz], empty_i, &
            [pack(lblk(1:nvar,1:nvar,1:nz),.true.), pack(dblk(1:nvar,1:nvar,1:nz),.true.), &
             pack(ublk(1:nvar,1:nvar,1:nz),.true.), pack(b(1:nvar,1:nz),.true.)], &
            empty_i, pack(prod(1:nvar,1:nz),.true.))

         prod = bits_to_dp(BITS_SNAN)
         call block_dble_mv(nvar, nz, p_l3, p_d3, p_u3, p_b2, p_pr2)
         call write_row_dp('block_dble_mv', cid, 0, [nvar, nz], empty_i, &
            [pack(lblk(1:nvar,1:nvar,1:nz),.true.), pack(dblk(1:nvar,1:nvar,1:nz),.true.), &
             pack(ublk(1:nvar,1:nvar,1:nz),.true.), pack(b(1:nvar,1:nz),.true.)], &
            empty_i, pack(prod(1:nvar,1:nz),.true.))

         if (nvar > 0 .and. nz > 0) then
            do k = 1, nz
               call dgetrf(nvar, nvar, dblk(:,:,k), nvar, ipiv(:,k), ierr)
            end do
            prod = bits_to_dp(BITS_SNAN)
            call do_LU_factored_block_dble_mv(p_l3, p_d3, p_u3, p_b2, ipiv(1:nvar,1:nz), p_pr2)
            call write_row_dp('do_LU_factored_block_dble_mv', cid, 0, [nvar, nz], pack(ipiv(1:nvar,1:nz),.true.), &
               [pack(lblk(1:nvar,1:nvar,1:nz),.true.), pack(dblk(1:nvar,1:nvar,1:nz),.true.), &
                pack(ublk(1:nvar,1:nvar,1:nz),.true.), pack(b(1:nvar,1:nz),.true.)], &
               empty_i, pack(prod(1:nvar,1:nz),.true.))
         end if

         ! Restore dblk & run block_multiply_xa (#362)
         do k = 1, nz
            do j = 1, nvar
               do i = 1, nvar
                  dblk(i,j,k) = merge(3.0_dp, det_val(i*3 + j*7 + k + c, 0), i == j)
               end do
            end do
         end do
         allocate(l1(max(1,nvar*nvar*nz)), d1(max(1,nvar*nvar*nz)), u1(max(1,nvar*nvar*nz)))
         allocate(x1(max(1,nvar*nz)), b1(max(1,nvar*nz)))
         if (nvar*nz > 0) then
            l1 = pack(lblk(1:nvar,1:nvar,1:nz),.true.)
            d1 = pack(dblk(1:nvar,1:nvar,1:nz),.true.)
            u1 = pack(ublk(1:nvar,1:nvar,1:nz),.true.)
            x1 = pack(b(1:nvar,1:nz),.true.)
            p_l1 => l1(1:nvar*nvar*nz); p_d1 => d1(1:nvar*nvar*nz); p_u1 => u1(1:nvar*nvar*nz)
            p_x1 => x1(1:nvar*nz); p_b1 => b1(1:nvar*nz)
         else
            p_l1 => l1(1:0); p_d1 => d1(1:0); p_u1 => u1(1:0)
            p_x1 => x1(1:0); p_b1 => b1(1:0)
         end if
         b1 = bits_to_dp(BITS_SNAN)
         call do_block_multiply_xa(nvar, nz, p_l1, p_d1, p_u1, p_x1, p_b1)
         call write_row_dp('do_block_multiply_xa', cid, 0, [nvar, nz], empty_i, &
            [p_l1, p_d1, p_u1, p_x1], empty_i, p_b1)
         b1 = bits_to_dp(BITS_SNAN)
         call block_multiply_xa(nvar, nz, p_l1, p_d1, p_u1, p_x1, p_b1)
         call write_row_dp('block_multiply_xa', cid, 0, [nvar, nz], empty_i, &
            [p_l1, p_d1, p_u1, p_x1], empty_i, p_b1)

         deallocate(lblk, dblk, ublk, b, prod, ipiv, l1, d1, u1, x1, b1)
      end do

      ! 2. Harwell-Boeing & Block tridiagonal I/O
      do c = 1, 3
         select case (c)
         case (1) ! empty nnz=0
            nvar = 2; nnz = 0
            allocate(colptr(nvar+1), rowind(1), vals(1))
            colptr = [1, 1, 1]; rowind = 1; vals = 0.0_dp
         case (2) ! normal + 3-digit negative exponent
            nvar = 3; nnz = 4
            allocate(colptr(nvar+1), rowind(nnz), vals(nnz))
            colptr = [1, 3, 4, 5]; rowind = [1, 2, 2, 3]
            vals = [2.0_dp, -1.0_dp, 1.2345678901234567e-105_dp, 3.5_dp]
         case (3) ! multi-line (> 10 cols, > 12 rowind, > 5 values)
            nvar = 11; nnz = 14
            allocate(colptr(nvar+1), rowind(nnz), vals(nnz))
            colptr = [1, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15]
            rowind = [1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 10, 11]
            do i = 1, nnz
               vals(i) = (-1.0_dp)**i * (dble(i) + 0.125_dp)
            end do
         end select
         write(cid, '(A,I0)') 'hb_', c
         open(newunit=iu, status='scratch', form='formatted', action='readwrite')
         call write_hbcode1(iu, nvar, nvar, nnz, vals(1:nnz), rowind(1:nnz), colptr, ierr)
         call slurp_unit_bytes(iu, txt)
         close(iu)
         call write_row_bytes('write_hbcode1', cid, ierr, [nvar, nvar, nnz], [colptr, rowind(1:nnz)], &
            vals(1:nnz), '', empty_i, txt, empty_r)

         open(newunit=iu, status='scratch', form='formatted', action='readwrite')
         call mtx_write_hbcode1(iu, nvar, nnz, vals(1:nnz), rowind(1:nnz), colptr, ierr)
         call slurp_unit_bytes(iu, txt2)
         close(iu)
         call write_row_bytes('mtx_write_hbcode1', cid, ierr, [nvar, nnz], [colptr, rowind(1:nnz)], &
            vals(1:nnz), '', empty_i, txt2, empty_r)

         call write_text_to_scratch(txt, iu)
         nullify(rd_vals, rd_rowind, rd_colptr)
         call read_hbcode1(iu, rd_nrow, rd_ncol, rd_nnz, rd_vals, rd_rowind, rd_colptr, ierr)
         close(iu)
         call write_row_bytes('read_hbcode1', cid, ierr, empty_i, empty_i, empty_r, txt, &
            [rd_nrow, rd_ncol, rd_nnz, rd_colptr, rd_rowind], '', rd_vals)
         if (associated(rd_vals)) deallocate(rd_vals, rd_rowind, rd_colptr)
         deallocate(colptr, rowind, vals)
      end do

      ! Sparse block & block tridiagonal I/O
      nvar = 2; nz = 3
      allocate(lblk(nvar,nvar,nz), dblk(nvar,nvar,nz), ublk(nvar,nvar,nz), p_a(nvar,nvar))
      do k = 1, nz
         do j = 1, nvar
            do i = 1, nvar
               dblk(i,j,k) = merge(2.5_dp * dble(k), 0.0_dp, i == j)
               lblk(i,j,k) = merge(-0.25_dp, 0.0_dp, i == 1 .and. j == 2)
               ublk(i,j,k) = merge(0.5_dp, 0.0_dp, i == 2 .and. j == 1)
            end do
         end do
      end do
      p_a = dblk(:,:,2)
      open(newunit=iu, status='scratch', form='formatted', action='readwrite')
      call write1_sparse_block(iu, nvar, p_a, ierr)
      call slurp_unit_bytes(iu, txt)
      close(iu)
      call write_row_bytes('write1_sparse_block', 'sblk_1', ierr, [nvar], empty_i, pack(p_a,.true.), &
         '', empty_i, txt, empty_r)
      call write_text_to_scratch(txt, iu)
      p_a = bits_to_dp(BITS_SNAN)
      call read1_sparse_block(iu, nvar, p_a, ierr)
      close(iu)
      call write_row_bytes('read1_sparse_block', 'sblk_1', ierr, [nvar], empty_i, empty_r, &
         txt, empty_i, '', pack(p_a,.true.))

      open(newunit=iu, status='scratch', form='formatted', action='readwrite')
      call write_block_tridiagonal(iu, nvar, nz, lblk, dblk, ublk, ierr)
      call slurp_unit_bytes(iu, txt)
      close(iu)
      call write_row_bytes('write_block_tridiagonal', 'btr_1', ierr, [nvar, nz], empty_i, &
         [pack(lblk,.true.), pack(dblk,.true.), pack(ublk,.true.)], '', empty_i, txt, empty_r)

      open(newunit=iu, status='scratch', form='formatted', action='readwrite')
      call mtx_write_block_tridiagonal(iu, nvar, nz, lblk, dblk, ublk, ierr)
      call slurp_unit_bytes(iu, txt2)
      close(iu)
      call write_row_bytes('mtx_write_block_tridiagonal', 'btr_1', ierr, [nvar, nz], empty_i, &
         [pack(lblk,.true.), pack(dblk,.true.), pack(ublk,.true.)], '', empty_i, txt2, empty_r)

      call write_text_to_scratch(txt, iu)
      nullify(rd_l, rd_d, rd_u)
      call read_block_tridiagonal(iu, rd_nvar, rd_nz, rd_l, rd_d, rd_u, ierr)
      close(iu)
      ! Note lblk(:,:,1) and ublk(:,:,nz) are unused by read_block_tridiagonal; zero them before emitting
      rd_l(1:nvar*nvar) = 0.0_dp
      rd_u(nvar*nvar*(nz-1)+1:nvar*nvar*nz) = 0.0_dp
      call write_row_bytes('read_block_tridiagonal', 'btr_1', ierr, empty_i, empty_i, empty_r, txt, &
         [rd_nvar, rd_nz], '', [rd_l, rd_d, rd_u])
      if (associated(rd_l)) deallocate(rd_l, rd_d, rd_u)

      call write_text_to_scratch(txt2, iu)
      nullify(rd_l, rd_d, rd_u)
      call mtx_read_block_tridiagonal(iu, rd_nvar, rd_nz, rd_l, rd_d, rd_u, ierr)
      close(iu)
      rd_l(1:nvar*nvar) = 0.0_dp
      rd_u(nvar*nvar*(nz-1)+1:nvar*nvar*nz) = 0.0_dp
      call write_row_bytes('mtx_read_block_tridiagonal', 'btr_1', ierr, empty_i, empty_i, empty_r, txt2, &
         [rd_nvar, rd_nz], '', [rd_l, rd_d, rd_u])
      if (associated(rd_l)) deallocate(rd_l, rd_d, rd_u)
      deallocate(lblk, dblk, ublk, p_a)

      ! 3. decsol_option, decsol_option_str, is_block_tridiagonal_decsol
      opt_out = decsol_option('lapack', ierr)
      call write_row_bytes('decsol_option', 'opt_lapack', ierr, empty_i, empty_i, empty_r, 'lapack', [opt_out], '', empty_r)
      opt_out = decsol_option('bcyclic_dble', ierr)
      call write_row_bytes('decsol_option', 'opt_bcyclic', ierr, empty_i, empty_i, empty_r, 'bcyclic_dble', [opt_out], '', empty_r)
      opt_out = decsol_option('unknown', ierr)
      call write_row_bytes('decsol_option', 'opt_unknown', ierr, empty_i, empty_i, empty_r, 'unknown', [opt_out], '', empty_r)

      opt_str = ''
      call decsol_option_str(lapack, opt_str, ierr)
      call write_row_bytes('decsol_option_str', 'str_lapack', ierr, [lapack], empty_i, empty_r, '', empty_i, &
         trim(opt_str), empty_r)
      opt_str = ''
      call decsol_option_str(bcyclic_dble, opt_str, ierr)
      call write_row_bytes('decsol_option_str', 'str_bcyclic', ierr, [bcyclic_dble], empty_i, empty_r, '', empty_i, &
         trim(opt_str), empty_r)
      opt_str = ''
      call decsol_option_str(99, opt_str, ierr)
      call write_row_bytes('decsol_option_str', 'str_unknown', ierr, [99], empty_i, empty_r, '', empty_i, &
         trim(opt_str), empty_r)

      call write_row_dp('is_block_tridiagonal_decsol', 'isb_lapack', 0, [lapack], empty_i, empty_r, &
         [merge(1, 0, is_block_tridiagonal_decsol(lapack))], empty_r)
      call write_row_dp('is_block_tridiagonal_decsol', 'isb_bcyclic', 0, [bcyclic_dble], empty_i, empty_r, &
         [merge(1, 0, is_block_tridiagonal_decsol(bcyclic_dble))], empty_r)
   end subroutine emit_block_mv_io_opts

end module mtx_r2_cases_a
