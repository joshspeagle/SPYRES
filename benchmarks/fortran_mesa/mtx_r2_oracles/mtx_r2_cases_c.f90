! SPDX-License-Identifier: GPL-3.0-or-later
! Phase B oracle cases (Part C, package P5 completion):
! - general my_lapack95.f90 my_gemv*/my_gemm*/my_getf2/my_getrs and the
!   mtx_lapack95.dek wrappers, with rectangular and padded extents
! - general mtx_solve_routines.inc my_gemv*/my_gemm*/my_getf2/my_getrs/my_getrs1
! - mtx_rcond / mtx_rcond_banded (trans 'N' and 'T', singular)
! - DGBSVX_* wrappers on singular and zero-row systems (sNaN-initialised x)
! - bcyclic_factor outputs, zero pivots and sparse = .true.

module mtx_r2_cases_c

   use const_def, only: dp
   use mtx_def
   use mtx_lib
   use dgbsvx_wrapper
   use bcyclic, only: bcyclic_factor, bcyclic_solve
   use my_lapack95, only: l95_gemv => my_gemv, l95_gemv_p1 => my_gemv_p1, &
      l95_gemv_mv => my_gemv_mv, l95_gemv_p_mv => my_gemv_p_mv, &
      l95_gemm => my_gemm, l95_gemm_p1 => my_gemm_p1, l95_gemm0_p1 => my_gemm0_p1, &
      l95_gemm_plus_mm => my_gemm_plus_mm, l95_getf2 => my_getf2, l95_getrs => my_getrs
   use mtx_solve_inc_mod, only: &
      inc_my_getf2 => my_getf2, inc_my_getrs => my_getrs, inc_my_getrs1 => my_getrs1, &
      inc_my_gemm => my_gemm, inc_my_gemm0_p1 => my_gemm0_p1, &
      inc_my_gemm_p1 => my_gemm_p1, inc_my_gemm_plus_mm => my_gemm_plus_mm, &
      inc_my_gemv => my_gemv, inc_my_gemv_mv => my_gemv_mv, &
      inc_my_gemv_p1 => my_gemv_p1, inc_my_gemv_p_mv => my_gemv_p_mv
   use mtx_r2_io
   use mtx_r2_cases_a, only: BITS_QNAN, BITS_PINF, BITS_SUBN, det_val
   implicit none

contains

   subroutine run_all_cases_c()
      call emit_gemm_gemv()
      call emit_getf2_getrs()
      call emit_rcond()
      call emit_dgbsvx_singular()
      call emit_bcyclic_more()
   end subroutine run_all_cases_c

   subroutine emit_gemm_gemv()
      integer :: c, m, n, k, lda, ldb, ldc, ldd, lde, i, j, mode
      real(dp), allocatable :: a(:,:), b(:,:), c_in(:,:), cm(:,:), d(:,:), e(:,:)
      real(dp), allocatable :: x(:), z(:), y_in(:), y(:)
      character(len=32) :: cid
      integer :: empty_i(0)

      do c = 1, 3
         select case (c)
         case (1); m = 3; n = 4; k = 2; lda = 4; ldb = 3; ldc = 5; ldd = 3; lde = 2
         case (2); m = 4; n = 4; k = 4; lda = 4; ldb = 4; ldc = 4; ldd = 4; lde = 4
         case (3); m = 5; n = 3; k = 5; lda = 6; ldb = 5; ldc = 5; ldd = 5; lde = 6
         end select
         mode = merge(1, 0, c == 2)
         write(cid, '(A,I0)') 'gm_', c
         allocate(a(lda,k), b(ldb,n), c_in(ldc,n), cm(ldc,n), d(ldd,k), e(lde,n))
         do j = 1, k
            do i = 1, lda
               a(i,j) = det_val(i*3 + j*7 + c, mode)
            end do
            do i = 1, ldd
               d(i,j) = det_val(i*5 + j*2 + c, 0)
            end do
         end do
         do j = 1, n
            do i = 1, ldb
               b(i,j) = merge(0.0_dp, det_val(i*11 + j*3 + c, 0), mod(i + j, 3) == 0)
            end do
            do i = 1, lde
               e(i,j) = merge(0.0_dp, det_val(i*7 + j*5 + c, 0), mod(i + 2*j, 4) == 0)
            end do
            do i = 1, ldc
               c_in(i,j) = det_val(i + j*9 + c, 0)
            end do
         end do

         cm = c_in; call l95_gemm(m, n, k, a, lda, b, ldb, cm, ldc)
         call row5('my_gemm', cid, cm)
         cm = c_in; call l95_gemm_p1(m, n, k, a, lda, b, ldb, cm, ldc)
         call row5('my_gemm_p1', cid, cm)
         cm = c_in; call l95_gemm0_p1(m, n, k, a, lda, b, ldb, cm, ldc)
         call row5('my_gemm0_p1', cid, cm)
         cm = c_in; call l95_gemm_plus_mm(m, n, k, a, b, d, e, cm)
         call row5('my_gemm_plus_mm', cid, cm)
         cm = c_in; call inc_my_gemm(m, n, k, a, lda, b, ldb, cm, ldc)
         call row5('inc:my_gemm', cid, cm)
         cm = c_in; call inc_my_gemm_p1(m, n, k, a, lda, b, ldb, cm, ldc)
         call row5('inc:my_gemm_p1', cid, cm)
         cm = c_in; call inc_my_gemm0_p1(m, n, k, a, lda, b, ldb, cm, ldc)
         call row5('inc:my_gemm0_p1', cid, cm)
         cm = c_in; call inc_my_gemm_plus_mm(m, n, k, a, b, d, e, cm)
         call row5('inc:my_gemm_plus_mm', cid, cm)

         ! gemv family: a(lda, n'), b(ldd, n') reused as the second matrix
         ! with n' = k columns.
         allocate(x(k), z(k), y_in(lda), y(lda))
         do j = 1, k
            x(j) = merge(0.0_dp, det_val(j*13 + c, 0), mod(j, 2) == 0)
            z(j) = merge(0.0_dp, det_val(j*17 + c, 0), mod(j + c, 3) == 0)
         end do
         do i = 1, lda
            y_in(i) = det_val(i*19 + c, 0)
         end do
         y = y_in; call l95_gemv(m, k, a, lda, x, y)
         call rowv('my_gemv', cid, y)
         y = y_in; call l95_gemv_p1(m, k, a, lda, x, y)
         call rowv('my_gemv_p1', cid, y)
         y = y_in; call l95_gemv_mv(m, k, a, x, d, z, y)
         call rowv('my_gemv_mv', cid, y)
         y = y_in; call l95_gemv_p_mv(m, k, a, x, d, z, y)
         call rowv('my_gemv_p_mv', cid, y)
         y = y_in; call inc_my_gemv(m, k, a, lda, x, y)
         call rowv('inc:my_gemv', cid, y)
         y = y_in; call inc_my_gemv_p1(m, k, a, lda, x, y)
         call rowv('inc:my_gemv_p1', cid, y)
         y = y_in; call inc_my_gemv_mv(m, k, a, x, d, z, y)
         call rowv('inc:my_gemv_mv', cid, y)
         y = y_in; call inc_my_gemv_p_mv(m, k, a, x, d, z, y)
         call rowv('inc:my_gemv_p_mv', cid, y)
         deallocate(a, b, c_in, cm, d, e, x, z, y_in, y)
      end do

   contains

      ! params: m, n, k, lda, ldb, ldc, ldd, lde; in: a, b, c_in, d, e; out: c
      subroutine row5(name, cid, cout)
         character(len=*), intent(in) :: name, cid
         real(dp), intent(in) :: cout(:,:)
         call write_row_dp(name, cid, 0, [m, n, k, lda, ldb, ldc, ldd, lde], empty_i, &
            [pack(a,.true.), pack(b,.true.), pack(c_in,.true.), pack(d,.true.), pack(e,.true.)], &
            empty_i, pack(cout,.true.))
      end subroutine row5

      ! params: m, n=k, lda, ldd; in: a, d, x, z, y_in; out: y
      subroutine rowv(name, cid, yout)
         character(len=*), intent(in) :: name, cid
         real(dp), intent(in) :: yout(:)
         call write_row_dp(name, cid, 0, [m, k, lda, ldd], empty_i, &
            [pack(a,.true.), pack(d,.true.), x, z, y_in], empty_i, yout)
      end subroutine rowv

   end subroutine emit_gemm_gemv

   subroutine emit_getf2_getrs()
      integer :: c, m, lda, ldb, nrhs, info, i, j
      real(dp) :: dlamch, sfmin
      real(dp), allocatable, target :: a_in(:,:), a(:,:), b_in(:,:), b(:,:), b1(:)
      integer, allocatable, target :: ipiv(:)
      real(dp), pointer :: p_a(:,:), p_b(:,:)
      integer, pointer :: p_ipiv(:)
      character(len=32) :: cid
      integer :: empty_i(0)

      sfmin = dlamch('S')
      do c = 1, 8
         select case (c)
         case (1); m = 3; lda = 3; nrhs = 2; ldb = 3
         case (2); m = 6; lda = 6; nrhs = 1; ldb = 6
         case (3); m = 3; lda = 4; nrhs = 2; ldb = 4   ! padding row joins maxloc
         case (4); m = 4; lda = 4; nrhs = 4; ldb = 4   ! 4x4 dispatch
         case (5); m = 5; lda = 5; nrhs = 1; ldb = 5   ! 5x1 dispatch
         case (6); m = 3; lda = 3; nrhs = 1; ldb = 3   ! zero pivot (info)
         case (7); m = 6; lda = 6; nrhs = 3; ldb = 6   ! tiny pivot below sfmin
         case (8); m = 4; lda = 4; nrhs = 2; ldb = 4   ! 4x2: generic getrs
         end select
         write(cid, '(A,I0)') 'lu_', c
         allocate(a_in(lda,m), a(lda,m), b_in(ldb,nrhs), b(ldb,nrhs), ipiv(m), b1(m))
         do j = 1, m
            do i = 1, lda
               a_in(i,j) = merge(3.0_dp + 0.5_dp*dble(i), det_val(i*5 + j*3 + c, 0), i == j)
            end do
         end do
         do j = 1, nrhs
            do i = 1, ldb
               b_in(i,j) = merge(0.0_dp, det_val(i*7 + j*11 + c, 0), mod(i + j, 4) == 0)
            end do
         end do
         if (c == 3) a_in(4,1) = 50.0_dp
         if (c == 6) a_in(:,2) = 0.0_dp
         if (c == 7) then
            a_in(:,1) = 0.0_dp; a_in(1,1) = bits_to_dp(BITS_SUBN); a_in(3,1) = -bits_to_dp(BITS_SUBN)
         end if
         if (c == 2) a_in(2,3) = bits_to_dp(BITS_QNAN)

         a = a_in; ipiv = 0; info = -99
         call l95_getf2(m, a, lda, ipiv, sfmin, info)
         call write_row_dp('my_getf2', cid, info, [m, lda], empty_i, [sfmin, pack(a_in,.true.)], ipiv, pack(a,.true.))
         a = a_in; ipiv = 0; info = -99
         call my_getf2_95(m, a, lda, ipiv, sfmin, info)
         call write_row_dp('my_getf2_95', cid, info, [m, lda], empty_i, [sfmin, pack(a_in,.true.)], ipiv, pack(a,.true.))
         if (c /= 6 .and. c /= 7) then
            b = b_in; p_a => a; p_b => b; p_ipiv => ipiv
            call l95_getrs(m, nrhs, p_a, lda, p_ipiv, p_b, ldb, info)
            call write_row_dp('my_getrs', cid, info, [m, nrhs, lda, ldb], ipiv, &
               [pack(a,.true.), pack(b_in,.true.)], empty_i, pack(b,.true.))
            b = b_in
            call my_getrs_95(m, nrhs, p_a, lda, p_ipiv, p_b, ldb, info)
            call write_row_dp('my_getrs_95', cid, info, [m, nrhs, lda, ldb], ipiv, &
               [pack(a,.true.), pack(b_in,.true.)], empty_i, pack(b,.true.))
         end if

         ! include copies (lda = m only: aj(m) = a(:,j))
         if (lda == m) then
            a = a_in; ipiv = 0; info = -99
            call inc_my_getf2(m, a, lda, ipiv, info)
            call write_row_dp('inc:my_getf2', cid, info, [m, lda], empty_i, pack(a_in,.true.), ipiv, pack(a,.true.))
            if (c /= 6 .and. c /= 7) then
               b = b_in
               call inc_my_getrs(m, nrhs, a, lda, ipiv, b, ldb, info)
               call write_row_dp('inc:my_getrs', cid, info, [m, nrhs, lda, ldb], ipiv, &
                  [pack(a,.true.), pack(b_in,.true.)], empty_i, pack(b,.true.))
               b1 = b_in(1:m,1)
               call inc_my_getrs1(m, a, lda, ipiv, b1, ldb, info)
               call write_row_dp('inc:my_getrs1', cid, info, [m, lda], ipiv, &
                  [pack(a,.true.), b_in(1:m,1)], empty_i, b1)
            end if
         end if
         deallocate(a_in, a, b_in, b, ipiv, b1)
      end do
   end subroutine emit_getf2_getrs

   subroutine emit_rcond()
      integer :: c, n, lda, info, i, j, kl, ku, ldab, m
      real(dp), allocatable :: a_in(:,:), a(:,:), ab_in(:,:), ab(:,:), work(:)
      integer, allocatable :: ipiv(:), iwork(:)
      real(dp) :: rcond
      character(len=1) :: tr
      character(len=32) :: cid
      integer :: empty_i(0)

      do c = 1, 6
         tr = merge('N', 'T', mod(c, 2) == 1)
         n = merge(4, 7, c <= 2)
         if (c >= 5) n = 3
         lda = n + merge(1, 0, c == 3)
         write(cid, '(A,I0)') 'rc_', c
         allocate(a_in(lda,n), a(lda,n), ipiv(n), iwork(n), work(4*n))
         do j = 1, n
            do i = 1, lda
               a_in(i,j) = merge(2.5_dp + dble(i), det_val(i*7 + j*5 + c, 0), i == j)
            end do
         end do
         if (c >= 5) a_in(:,2) = 0.0_dp ! singular: rcond unassigned
         a = a_in; ipiv = 0; rcond = -1.0_dp
         call mtx_rcond(tr, n, lda, a, ipiv, rcond, work, iwork, info)
         call write_row_dp('mtx_rcond', cid, info, [n, lda, merge(1, 0, tr == 'N')], empty_i, &
            pack(a_in,.true.), ipiv, [rcond, pack(a,.true.)])
         deallocate(a_in, a, ipiv, iwork, work)
      end do

      do c = 1, 6
         tr = merge('n', 't', mod(c, 2) == 1)
         select case ((c + 1) / 2)
         case (1); n = 6; m = 6; kl = 1; ku = 2
         case (2); n = 5; m = 5; kl = 2; ku = 0
         case (3); n = 4; m = 4; kl = 1; ku = 1
         end select
         ldab = 2*kl + ku + 1 + merge(1, 0, c == 3)
         write(cid, '(A,I0)') 'rcb_', c
         allocate(ab_in(ldab,n), ab(ldab,n), ipiv(n), iwork(n), work(3*n))
         ab_in = 0.0_dp
         do j = 1, n
            do i = max(1, j - ku), min(m, j + kl)
               ab_in(kl + ku + 1 + i - j, j) = merge(4.0_dp + dble(j), det_val(i*3 + j*11 + c, 0), i == j)
            end do
            ! rows 1..kl hold workspace that DLANGB reads (kl shift)
            do i = 1, kl
               ab_in(i, j) = 0.5_dp * det_val(i + j*13 + c, 0)
            end do
         end do
         if (c >= 5) then
            do i = 1, ldab
               ab_in(i, 3) = 0.0_dp
            end do
         end if
         ab = ab_in; ipiv = 0; rcond = -1.0_dp
         call mtx_rcond_banded(tr, m, n, ku, kl, ab, ldab, ipiv, rcond, work, iwork, info)
         call write_row_dp('mtx_rcond_banded', cid, info, [m, n, ku, kl, ldab, merge(1, 0, tr == 'n')], &
            empty_i, pack(ab_in,.true.), ipiv, [rcond, pack(ab,.true.)])
         deallocate(ab_in, ab, ipiv, iwork, work)
      end do
   end subroutine emit_rcond

   subroutine emit_dgbsvx_singular()
      integer :: c, n, ku, kl, nb, i, j, k, ierr, nblocks, nvar
      real(dp), allocatable :: bands(:,:), x(:), b(:), pc_band(:)
      real(dp), allocatable :: ublk(:,:,:), lblk(:,:,:), dblk(:,:,:), r_pc(:,:), x_blk(:,:), b_blk(:,:)
      real(dp) :: rcond
      character(len=32) :: cid
      integer :: empty_i(0)

      ! Banded: c=1 zero pivot (zero column 2), c=2 zero row 3 (pc = 0),
      ! c=3 ill-conditioned (rcond < 1d-12, solution computed).
      do c = 1, 3
         n = 5; ku = 1; kl = 1; nb = ku + kl + 1
         write(cid, '(A,I0)') 'dgbs_', c
         allocate(bands(nb, n), x(n), b(n), pc_band(n))
         bands = 0.0_dp
         do i = 1, n
            bands(ku + 1, i) = 4.0_dp + dble(i)
            if (i <= n - 1) bands(ku, i) = 0.5_dp * det_val(i, 0)
            if (i <= n - 1) bands(ku + 2, i) = 1.0_dp + 0.1_dp * dble(i)
            b(i) = 1.0_dp + 0.5_dp * dble(i)
         end do
         if (c == 1) then
            ! column 2 of A: A(1,2) = bands(1,1), A(2,2) = bands(2,2), A(3,2) = bands(3,2)
            bands(1, 1) = 0.0_dp; bands(2, 2) = 0.0_dp; bands(3, 2) = 0.0_dp
         else if (c == 2) then
            ! row 3 of A: A(3,2) = bands(3,2), A(3,3) = bands(2,3), A(3,4) = bands(1,3)
            bands(3, 2) = 0.0_dp; bands(2, 3) = 0.0_dp; bands(1, 3) = 0.0_dp
         else
            bands(2, :) = 1.0_dp; bands(1, 1:n-1) = 1.0_dp; bands(3, 1:n-1) = 1.0_dp
            bands(2, 3) = 1.0_dp + 1.0e-15_dp
         end if
         x = 0.0_dp; pc_band = 0.0_dp
         call DGBSVX_banded_wrapper(n, ku, kl, bands, x, b, pc_band, ierr)
         call write_row_dp('DGBSVX_banded_wrapper', cid, ierr, [n, ku, kl], empty_i, [pack(bands,.true.), b], &
            empty_i, [x, pc_band])
         deallocate(bands, x, b, pc_band)
      end do

      ! Tridiagonal: c=1 zero pivot (dblk 2 zero column, isolated), c=2 zero block row.
      do c = 1, 2
         nblocks = 3; nvar = 2
         write(cid, '(A,I0)') 'dgts_', c
         allocate(ublk(nvar,nvar,nblocks-1), lblk(nvar,nvar,nblocks-1), dblk(nvar,nvar,nblocks))
         allocate(r_pc(nvar,nblocks), x_blk(nvar,nblocks), b_blk(nvar,nblocks))
         do k = 1, nblocks
            do j = 1, nvar
               b_blk(j,k) = 1.0_dp + 0.25_dp * dble(j + k)
               do i = 1, nvar
                  dblk(i,j,k) = merge(6.0_dp + dble(i + k), 0.25_dp * det_val(i*3+j+k, 0), i == j)
                  if (k < nblocks) then
                     ublk(i,j,k) = 0.125_dp * det_val(i*5+j+k, 0)
                     lblk(i,j,k) = 0.125_dp * det_val(i*7+j+k, 0)
                  end if
               end do
            end do
         end do
         if (c == 1) then
            ! global column 3 = dblk(:,1,2), ublk(:,1,1), lblk(:,1,2)
            dblk(:,1,2) = 0.0_dp; ublk(:,1,1) = 0.0_dp; lblk(:,1,2) = 0.0_dp
         else
            ! block row 2: lblk(:,:,1), dblk(:,:,2), ublk(:,:,2)
            lblk(:,:,1) = 0.0_dp; dblk(:,:,2) = 0.0_dp; ublk(:,:,2) = 0.0_dp
         end if
         x_blk = 0.0_dp; r_pc = 0.0_dp; rcond = -1.0_dp
         call DGBSVX_tridiagonal_wrapper(ublk, lblk, dblk, r_pc, x_blk, b_blk, nblocks, nvar, rcond, ierr)
         call write_row_dp('DGBSVX_tridiagonal_wrapper', cid, ierr, [nblocks, nvar], empty_i, &
            [pack(ublk,.true.), pack(lblk,.true.), pack(dblk,.true.), pack(b_blk,.true.)], &
            empty_i, [pack(x_blk,.true.), pack(r_pc,.true.), rcond])
         deallocate(ublk, lblk, dblk, r_pc, x_blk, b_blk)
      end do
   end subroutine emit_dgbsvx_singular

   subroutine emit_bcyclic_more()
      integer :: c, nvar, nz, i, j, k, ierr, lrd, lid
      real(dp), allocatable, target :: l_s(:), d_s(:), u_s(:), r_s(:)
      real(dp), allocatable, target :: lblk(:), dblk(:), ublk(:), brhs(:), rp(:)
      integer, allocatable, target :: ipiv(:), ip(:)
      real(dp), pointer :: p_l(:), p_d(:), p_u(:), p_r(:), p_rp(:)
      integer, pointer :: p_ipiv(:), p_ip(:)
      logical :: sparse
      character(len=32) :: cid

      lrd = 0; lid = 0
      do c = 1, 6
         sparse = .false.
         select case (c)
         case (1); nvar = 3; nz = 6     ! factor outputs
         case (2); nvar = 4; nz = 3     ! 4x4 my_getf2 dispatch
         case (3); nvar = 2; nz = 5     ! zero pivot in an even block
         case (4); nvar = 2; nz = 4     ! zero pivot in block 1
         case (5); nvar = 2; nz = 3; sparse = .true.
         case (6); nvar = 3; nz = 7
         end select
         write(cid, '(A,I0)') 'bcf_', c
         allocate(l_s(nvar*nvar*nz), d_s(nvar*nvar*nz), u_s(nvar*nvar*nz), r_s(nvar*nz))
         allocate(lblk(nvar*nvar*nz), dblk(nvar*nvar*nz), ublk(nvar*nvar*nz), brhs(nvar*nz))
         allocate(ipiv(nvar*nz), rp(1), ip(1))
         l_s = 0.0_dp; u_s = 0.0_dp
         do k = 1, nz
            do j = 1, nvar
               r_s(j + (k-1)*nvar) = merge(0.0_dp, 1.0_dp + 0.125_dp * dble(j + k), mod(j + k, 5) == 0)
               do i = 1, nvar
                  d_s(i + (j-1)*nvar + (k-1)*nvar*nvar) = merge(5.0_dp + 0.2_dp*dble(i), det_val(i*3+j*5+k+c, 0), i == j)
                  if (k > 1) l_s(i + (j-1)*nvar + (k-1)*nvar*nvar) = 0.25_dp * det_val(i*7+j*2+k+c, 0)
                  if (k < nz) u_s(i + (j-1)*nvar + (k-1)*nvar*nvar) = 0.25_dp * det_val(i*5+j*11+k+c, 0)
               end do
            end do
         end do
         if (c == 3) then
            ! block 2 (even, factored at level 1): zero column 1
            d_s(1 + (2-1)*nvar*nvar) = 0.0_dp; d_s(2 + (2-1)*nvar*nvar) = 0.0_dp
         else if (c == 4) then
            ! block 1 reduced last: zero it and its coupling to block 2
            d_s(1:nvar*nvar) = 0.0_dp; u_s(1:nvar*nvar) = 0.0_dp
            l_s(nvar*nvar+1:2*nvar*nvar) = 0.0_dp
         end if
         lblk = l_s; dblk = d_s; ublk = u_s; brhs = r_s; ipiv = 0
         p_l => lblk; p_d => dblk; p_u => ublk; p_r => brhs; p_ipiv => ipiv; p_rp => rp; p_ip => ip
         call bcyclic_factor(p_l, p_d, p_u, p_ipiv, p_r, nvar, nz, sparse, lrd, p_rp, lid, p_ip, ierr)
         call write_row_dp('bcyclic_factor', cid, ierr, [nvar, nz, merge(1, 0, sparse)], ipiv, &
            [l_s, d_s, u_s], empty_i_fn(), [lblk, dblk, ublk])
         if (ierr == 0) then
            call bcyclic_solve(p_l, p_d, p_u, p_ipiv, p_r, nvar, nz, sparse, lrd, p_rp, lid, p_ip, ierr)
            call write_row_dp('bcyclic_solve', cid, ierr, [nvar, nz], ipiv, [l_s, d_s, u_s, r_s], &
               empty_i_fn(), brhs)
         end if
         deallocate(l_s, d_s, u_s, r_s, lblk, dblk, ublk, brhs, ipiv, rp, ip)
      end do
   contains
      function empty_i_fn() result(e)
         integer :: e(0)
      end function empty_i_fn
   end subroutine emit_bcyclic_more

end module mtx_r2_cases_c
