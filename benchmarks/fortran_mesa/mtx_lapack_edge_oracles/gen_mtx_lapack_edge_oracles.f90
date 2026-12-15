! SPDX-License-Identifier: GPL-3.0-or-later
! IEEE-754 hex oracle generator for #1411 (dgeequ/dgbequ maxsd operand order,
! my_getf2 maxloc NaN/tie behavior) and #1412 (zero-pivot continuation in
! my_getf2/dgbtf2 and zero-pivot IEEE propagation in my_getrs/dgetrs/dgbtrs).
!
! Links MESA 26.4.1 mtx/public/mtx_solve_routines.inc (via mtx_solve_inc_mod)
! and MESA SDK liblapack.a / libblas.a. Dense LU matrices are packed/emitted in
! row-major order to match spyres_mtx::dense; banded storage ab(ldab, n) is
! emitted in row-major (row, col) order to match spyres_mtx::band.

program gen_mtx_lapack_edge_oracles

   use const_def, only: dp
   use iso_fortran_env, only: int64
   use mtx_solve_inc_mod, only: my_getf2, my_getrs, my_getrs1
   implicit none

   integer(int64), parameter :: BITS_NAN_P = int(z'7FF8123456789ABC', int64)
   integer(int64), parameter :: BITS_POS_INF = int(z'7FF0000000000000', int64)
   integer, parameter :: OUT_UNIT = 42

   external :: dgeequ, dgbequ, dgetrs, dgbtf2, dgbtrs

   character(len=512) :: out_path
   character(len=256) :: sdk_ver
   integer :: argc, lstat
   real(dp) :: nan_p, pos_inf

   nan_p = transfer(BITS_NAN_P, nan_p)
   pos_inf = transfer(BITS_POS_INF, pos_inf)

   argc = command_argument_count()
   if (argc < 1) then
      out_path = 'mesa_26_4_1_mtx_lapack_edge_oracles.tsv'
   else
      call get_command_argument(1, out_path)
   end if

   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver, status=lstat)
   if (lstat /= 0 .or. len_trim(sdk_ver) == 0) sdk_ver = 'unknown'

   open(unit=OUT_UNIT, file=trim(out_path), status='replace', action='write')
   write(OUT_UNIT, '(A)') '# MESA r26.4.1 IEEE-754 Z16.16 hex oracles for LAPACK/mtx maxsd, maxloc, and zero-pivot edge cases (#1411, #1412)'
   write(OUT_UNIT, '(A)') '# Generated from mtx/public/mtx_solve_routines.inc and MESA SDK liblapack.a/libblas.a under MESA SDK ' // trim(sdk_ver)
   write(OUT_UNIT, '(A)') '# Columns: routine<TAB>case_id<TAB>info<TAB>ipiv<TAB>out_hex'

   call emit_dgeequ_cases()
   call emit_dgbequ_cases()
   call emit_my_getf2_cases()
   call emit_dense_solve_cases()
   call emit_dgbtf2_cases()
   call emit_dgbtrs_cases()

   close(OUT_UNIT)

contains

   pure function hex64(x) result(s)
      real(dp), intent(in) :: x
      character(len=16) :: s
      integer(int64) :: bits
      bits = transfer(x, bits)
      write(s, '(Z16.16)') bits
   end function hex64

   subroutine write_oracle_row(routine, case_id, info, ipiv, out_vals)
      character(len=*), intent(in) :: routine, case_id
      integer, intent(in) :: info
      integer, intent(in) :: ipiv(:)
      real(dp), intent(in) :: out_vals(:)
      character(len=1) :: tab
      integer :: i
      tab = achar(9)
      write(OUT_UNIT, '(A,A,A,A,I0,A)', advance='no') &
         trim(routine), tab, trim(case_id), tab, info, tab
      if (size(ipiv) == 0) then
         write(OUT_UNIT, '(A)', advance='no') '-'
      else
         do i = 1, size(ipiv)
            if (i > 1) write(OUT_UNIT, '(A)', advance='no') ','
            write(OUT_UNIT, '(I0)', advance='no') ipiv(i)
         end do
      end if
      write(OUT_UNIT, '(A)', advance='no') tab
      if (size(out_vals) == 0) then
         write(OUT_UNIT, '(A)', advance='no') '-'
      else
         do i = 1, size(out_vals)
            if (i > 1) write(OUT_UNIT, '(A)', advance='no') ','
            write(OUT_UNIT, '(A)', advance='no') hex64(out_vals(i))
         end do
      end if
      write(OUT_UNIT, '(A)') ''
   end subroutine write_oracle_row

   subroutine fill_dense_rm(n, rm, a)
      integer, intent(in) :: n
      real(dp), intent(in) :: rm(:)
      real(dp), intent(out) :: a(n, n)
      integer :: i, j
      do i = 1, n
         do j = 1, n
            a(i, j) = rm((i - 1) * n + j)
         end do
      end do
   end subroutine fill_dense_rm

   subroutine pack_dense_rm(n, a, rm)
      integer, intent(in) :: n
      real(dp), intent(in) :: a(n, n)
      real(dp), intent(out) :: rm(n * n)
      integer :: i, j
      do i = 1, n
         do j = 1, n
            rm((i - 1) * n + j) = a(i, j)
         end do
      end do
   end subroutine pack_dense_rm

   subroutine fill_band_equ(n, kl, ku, rm_dense, ab_equ, ldab_equ)
      integer, intent(in) :: n, kl, ku, ldab_equ
      real(dp), intent(in) :: rm_dense(:)
      real(dp), intent(out) :: ab_equ(ldab_equ, n)
      integer :: i, j
      ab_equ = 0.0_dp
      do i = 1, n
         do j = max(1, i - kl), min(n, i + ku)
            ab_equ(ku + 1 + i - j, j) = rm_dense((i - 1) * n + j)
         end do
      end do
   end subroutine fill_band_equ

   subroutine fill_band_trf(n, kl, ku, rm_dense, ab, ldab)
      integer, intent(in) :: n, kl, ku, ldab
      real(dp), intent(in) :: rm_dense(:)
      real(dp), intent(out) :: ab(ldab, n)
      integer :: i, j
      ab = 0.0_dp
      do i = 1, n
         do j = max(1, i - kl), min(n, i + ku)
            ab(kl + ku + 1 + i - j, j) = rm_dense((i - 1) * n + j)
         end do
      end do
   end subroutine fill_band_trf

   subroutine pack_ab_rm(ldab, n, ab, rm)
      integer, intent(in) :: ldab, n
      real(dp), intent(in) :: ab(ldab, n)
      real(dp), intent(out) :: rm(ldab * n)
      integer :: r, c
      do r = 1, ldab
         do c = 1, n
            rm((r - 1) * n + c) = ab(r, c)
         end do
      end do
   end subroutine pack_ab_rm

   subroutine run_dgeequ_case(case_id, rm)
      character(len=*), intent(in) :: case_id
      real(dp), intent(in) :: rm(4)
      real(dp) :: a(2, 2), r(2), c(2), rowcnd, colcnd, amax, packed(7)
      integer :: empty_i(0), info
      call fill_dense_rm(2, rm, a)
      call dgeequ(2, 2, a, 2, r, c, rowcnd, colcnd, amax, info)
      packed = [amax, rowcnd, colcnd, r(1), r(2), c(1), c(2)]
      call write_oracle_row('dgeequ', case_id, info, empty_i, packed)
   end subroutine run_dgeequ_case

   subroutine emit_dgeequ_cases()
      call run_dgeequ_case('nan_r0c0', [nan_p, 2.0_dp, 1.0_dp, 4.0_dp])
      call run_dgeequ_case('nan_r1c0', [1.0_dp, 4.0_dp, nan_p, 2.0_dp])
      call run_dgeequ_case('nan_row0', [nan_p, nan_p, 1.0_dp, 2.0_dp])
   end subroutine emit_dgeequ_cases

   subroutine run_dgbequ_case(case_id, rm)
      character(len=*), intent(in) :: case_id
      real(dp), intent(in) :: rm(9)
      integer, parameter :: N = 3, KL = 1, KU = 1, LDAB = KL + KU + 1
      real(dp) :: ab(LDAB, N), r(N), c(N), rowcnd, colcnd, amax, packed(9)
      integer :: empty_i(0), info
      call fill_band_equ(N, KL, KU, rm, ab, LDAB)
      call dgbequ(N, N, KL, KU, ab, LDAB, r, c, rowcnd, colcnd, amax, info)
      packed = [amax, rowcnd, colcnd, r(1), r(2), r(3), c(1), c(2), c(3)]
      call write_oracle_row('dgbequ', case_id, info, empty_i, packed)
   end subroutine run_dgbequ_case

   subroutine emit_dgbequ_cases()
      call run_dgbequ_case('nan_r0c0', &
         [nan_p, 2.0_dp, 0.0_dp, 1.0_dp, 3.0_dp, 1.0_dp, 0.0_dp, 1.5_dp, 4.0_dp])
      call run_dgbequ_case('nan_r1c0', &
         [1.0_dp, 2.0_dp, 0.0_dp, nan_p, 3.0_dp, 1.0_dp, 0.0_dp, 1.5_dp, 4.0_dp])
   end subroutine emit_dgbequ_cases

   subroutine run_getf2_2x2(case_id, rm)
      character(len=*), intent(in) :: case_id
      real(dp), intent(in) :: rm(4)
      real(dp) :: a2(2, 2), rm2(4)
      integer :: ipiv2(2), info
      call fill_dense_rm(2, rm, a2)
      ipiv2 = 0
      call my_getf2(2, a2, 2, ipiv2, info)
      call pack_dense_rm(2, a2, rm2)
      call write_oracle_row('my_getf2', case_id, info, ipiv2, rm2)
   end subroutine run_getf2_2x2

   subroutine emit_my_getf2_cases()
      real(dp) :: a3(3, 3), rm3(9)
      integer :: ipiv3(3), info

      call run_getf2_2x2('zero_col0_continues', [0.0_dp, 1.0_dp, 0.0_dp, 2.0_dp])
      call run_getf2_2x2('zero_col1_last', [1.0_dp, 2.0_dp, 2.0_dp, 4.0_dp])
      call run_getf2_2x2('nan_r0c0_skips_nan', [nan_p, 1.0_dp, 1.0_dp, 2.0_dp])
      call run_getf2_2x2('zero_r0c0_nan_r1c0', [0.0_dp, 1.0_dp, nan_p, 2.0_dp])
      call run_getf2_2x2('zero_r0c0_inf_r1c0', [0.0_dp, 1.0_dp, pos_inf, 2.0_dp])
      call run_getf2_2x2('all_nan_col0', [nan_p, 1.0_dp, nan_p, 2.0_dp])
      call run_getf2_2x2('tie_abs_col0', [-2.0_dp, 1.0_dp, 2.0_dp, 3.0_dp])

      call fill_dense_rm(3, &
         [0.0_dp, 1.0_dp, 2.0_dp, 0.0_dp, 3.0_dp, 4.0_dp, 0.0_dp, 1.0_dp, 5.0_dp], a3)
      ipiv3 = 0
      call my_getf2(3, a3, 3, ipiv3, info)
      call pack_dense_rm(3, a3, rm3)
      call write_oracle_row('my_getf2', 'early_zero_col0_3x3', info, ipiv3, rm3)
   end subroutine emit_my_getf2_cases

   subroutine emit_dense_solve_cases()
      real(dp) :: lu_u1(2, 2), lu_u0(2, 2), b1(2), bmat(2, 2), bmat_rm(4)
      integer :: ip2(2), info

      ip2 = [1, 2]
      call fill_dense_rm(2, [2.0_dp, 1.0_dp, 0.5_dp, 0.0_dp], lu_u1)
      call fill_dense_rm(2, [0.0_dp, 1.0_dp, 0.5_dp, 2.0_dp], lu_u0)

      b1 = [1.0_dp, 2.0_dp]
      call my_getrs1(2, lu_u1, 2, ip2, b1, 2, info)
      call write_oracle_row('my_getrs1', 'zero_u11_nz_rhs', info, ip2, b1)

      b1 = [2.0_dp, 1.0_dp]
      call my_getrs1(2, lu_u1, 2, ip2, b1, 2, info)
      call write_oracle_row('my_getrs1', 'zero_u11_zero_b1', info, ip2, b1)

      call fill_dense_rm(2, [1.0_dp, 2.0_dp, 2.0_dp, 1.0_dp], bmat)
      call my_getrs(2, 2, lu_u1, 2, ip2, bmat, 2, info)
      call pack_dense_rm(2, bmat, bmat_rm)
      call write_oracle_row('my_getrs', 'zero_u11_multi_rhs', info, ip2, bmat_rm)

      b1 = [1.0_dp, 2.0_dp]
      call dgetrs('T', 2, 1, lu_u1, 2, ip2, b1, 2, info)
      call write_oracle_row('dgetrs_t', 'zero_u11_nz_rhs', info, ip2, b1)

      b1 = [0.0_dp, 4.0_dp]
      call dgetrs('T', 2, 1, lu_u0, 2, ip2, b1, 2, info)
      call write_oracle_row('dgetrs_t', 'zero_u00_zero_b0', info, ip2, b1)
   end subroutine emit_dense_solve_cases

   subroutine run_dgbtf2_case(case_id, rm)
      character(len=*), intent(in) :: case_id
      real(dp), intent(in) :: rm(9)
      integer, parameter :: N = 3, KL = 1, KU = 1, LDAB = 2 * KL + KU + 1
      real(dp) :: ab(LDAB, N), ab_rm(LDAB * N)
      integer :: ipiv(N), info
      call fill_band_trf(N, KL, KU, rm, ab, LDAB)
      ipiv = 0
      call dgbtf2(N, N, KL, KU, ab, LDAB, ipiv, info)
      call pack_ab_rm(LDAB, N, ab, ab_rm)
      call write_oracle_row('dgbtf2', case_id, info, ipiv, ab_rm)
   end subroutine run_dgbtf2_case

   subroutine emit_dgbtf2_cases()
      call run_dgbtf2_case('zero_col0_continues', &
         [0.0_dp, 2.0_dp, 0.0_dp, 0.0_dp, 3.0_dp, 1.0_dp, 0.0_dp, 1.5_dp, 4.0_dp])
      call run_dgbtf2_case('zero_col1_continues', &
         [2.0_dp, 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 3.0_dp])
      call run_dgbtf2_case('zero_col2_last', &
         [1.0_dp, 2.0_dp, 0.0_dp, 2.0_dp, 4.0_dp, 0.0_dp, 0.0_dp, 1.0_dp, 0.0_dp])
      call run_dgbtf2_case('nan_r0c0_keeps_row0', &
         [nan_p, 2.0_dp, 0.0_dp, 1.0_dp, 3.0_dp, 1.0_dp, 0.0_dp, 1.5_dp, 4.0_dp])
      call run_dgbtf2_case('tie_abs_col0', &
         [-2.0_dp, 1.0_dp, 0.0_dp, 2.0_dp, 3.0_dp, 1.0_dp, 0.0_dp, 1.5_dp, 4.0_dp])
   end subroutine emit_dgbtf2_cases

   subroutine emit_dgbtrs_cases()
      integer, parameter :: N = 3, KL = 1, KU = 1, LDAB = 2 * KL + KU + 1
      real(dp) :: ab_u1(LDAB, N), ab_u0(LDAB, N), b(N)
      integer :: ip3(N), info

      ip3 = [1, 2, 3]
      call fill_band_trf(N, KL, KU, &
         [2.0_dp, 1.0_dp, 0.0_dp, 0.5_dp, 0.0_dp, 1.0_dp, 0.0_dp, 0.25_dp, 4.0_dp], &
         ab_u1, LDAB)
      call fill_band_trf(N, KL, KU, &
         [0.0_dp, 1.0_dp, 0.0_dp, 0.5_dp, 2.0_dp, 1.0_dp, 0.0_dp, 0.25_dp, 4.0_dp], &
         ab_u0, LDAB)

      b = [1.0_dp, 2.0_dp, 3.0_dp]
      call dgbtrs('N', N, KL, KU, 1, ab_u1, LDAB, ip3, b, N, info)
      call write_oracle_row('dgbtrs_n', 'zero_u11_nz_rhs', info, ip3, b)

      b = [2.0_dp, 1.0_dp, 4.0_dp]
      call dgbtrs('N', N, KL, KU, 1, ab_u1, LDAB, ip3, b, N, info)
      call write_oracle_row('dgbtrs_n', 'zero_u11_zero_b1', info, ip3, b)

      b = [1.0_dp, 2.0_dp, 3.0_dp]
      call dgbtrs('T', N, KL, KU, 1, ab_u1, LDAB, ip3, b, N, info)
      call write_oracle_row('dgbtrs_t', 'zero_u11_nz_rhs', info, ip3, b)

      b = [0.0_dp, 2.0_dp, 4.0_dp]
      call dgbtrs('T', N, KL, KU, 1, ab_u0, LDAB, ip3, b, N, info)
      call write_oracle_row('dgbtrs_t', 'zero_u00_zero_b0', info, ip3, b)
   end subroutine emit_dgbtrs_cases

end program gen_mtx_lapack_edge_oracles
