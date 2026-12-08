! SPDX-License-Identifier: GPL-3.0-or-later
! IEEE-754 Z16.16 / Z32.32 / byte-hex TSV formatting helpers for gen_mtx_r2_oracles.

module mtx_r2_io

   use const_def, only: dp, qp
   use iso_fortran_env, only: int64, iostat_end, iostat_eor
   implicit none

   integer, parameter :: out_unit = 41

contains

   subroutine write_tsv_header(tsv_path)
      character(len=*), intent(in) :: tsv_path
      character(len=256) :: sdk_ver
      integer :: lstat
      open(unit=out_unit, file=trim(tsv_path), status='replace', action='write')
      call get_environment_variable('MESASDK_VERSION_STR', sdk_ver, status=lstat)
      if (lstat /= 0 .or. len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
      write(out_unit, '(A)') '# MESA r26.4.1 IEEE-754 Z16.16 hex oracles for module mtx (#1528)'
      write(out_unit, '(A)') '# Generated from compiled libmtx.a and mtx/public/mtx_solve_routines.inc under MESA SDK ' // trim(sdk_ver)
      write(out_unit, '(A)') '# Columns: routine<TAB>case_id<TAB>status<TAB>params<TAB>in_ints<TAB>in_hex<TAB>out_ints<TAB>out_hex'
   end subroutine write_tsv_header

   subroutine close_tsv()
      close(out_unit)
   end subroutine close_tsv

   pure function hex64(x) result(s)
      real(dp), intent(in) :: x
      character(len=16) :: s
      integer(int64) :: bits
      bits = transfer(x, bits)
      write(s, '(Z16.16)') bits
   end function hex64

   pure function hex128(x) result(s)
      real(qp), intent(in) :: x
      character(len=32) :: s
      integer(int64) :: w(2)
      w = transfer(x, w)
      ! Little-endian x86_64: w(2) is high 64 bits, w(1) is low 64 bits.
      write(s, '(Z16.16,Z16.16)') w(2), w(1)
   end function hex128

   pure function bits_to_dp(bits) result(x)
      integer(int64), intent(in) :: bits
      real(dp) :: x
      x = transfer(bits, x)
   end function bits_to_dp

   subroutine write_row_dp(routine, case_id, status, params, in_ints, in_vals, out_ints, out_vals)
      character(len=*), intent(in) :: routine, case_id
      integer, intent(in) :: status
      integer, intent(in) :: params(:), in_ints(:), out_ints(:)
      real(dp), intent(in) :: in_vals(:), out_vals(:)
      character(len=1) :: tab
      tab = achar(9)
      write(out_unit, '(A,A,A,A,I0)', advance='no') trim(routine), tab, trim(case_id), tab, status
      call write_int_field(params)
      call write_int_field(in_ints)
      call write_hex64_field(in_vals)
      call write_int_field(out_ints)
      call write_hex64_field(out_vals)
      write(out_unit, '(A)') ''
   end subroutine write_row_dp

   subroutine write_row_qp(routine, case_id, status, params, in_ints, in_vals, out_ints, out_qvals)
      character(len=*), intent(in) :: routine, case_id
      integer, intent(in) :: status
      integer, intent(in) :: params(:), in_ints(:), out_ints(:)
      real(dp), intent(in) :: in_vals(:)
      real(qp), intent(in) :: out_qvals(:)
      character(len=1) :: tab
      tab = achar(9)
      write(out_unit, '(A,A,A,A,I0)', advance='no') trim(routine), tab, trim(case_id), tab, status
      call write_int_field(params)
      call write_int_field(in_ints)
      call write_hex64_field(in_vals)
      call write_int_field(out_ints)
      call write_hex128_field(out_qvals)
      write(out_unit, '(A)') ''
   end subroutine write_row_qp

   subroutine write_row_bytes(routine, case_id, status, params, in_ints, in_vals, in_bytes, out_ints, out_bytes, out_vals)
      character(len=*), intent(in) :: routine, case_id
      integer, intent(in) :: status
      integer, intent(in) :: params(:), in_ints(:), out_ints(:)
      real(dp), intent(in) :: in_vals(:), out_vals(:)
      character(len=*), intent(in) :: in_bytes, out_bytes
      character(len=1) :: tab
      tab = achar(9)
      write(out_unit, '(A,A,A,A,I0)', advance='no') trim(routine), tab, trim(case_id), tab, status
      call write_int_field(params)
      call write_int_field(in_ints)
      if (len(in_bytes) > 0) then
         call write_bytes_hex_field(in_bytes)
      else
         call write_hex64_field(in_vals)
      end if
      call write_int_field(out_ints)
      if (len(out_bytes) > 0) then
         call write_bytes_hex_field(out_bytes)
      else
         call write_hex64_field(out_vals)
      end if
      write(out_unit, '(A)') ''
   end subroutine write_row_bytes

   subroutine write_int_field(arr)
      integer, intent(in) :: arr(:)
      integer :: i
      character(len=1) :: tab
      tab = achar(9)
      write(out_unit, '(A)', advance='no') tab
      if (size(arr) == 0) then
         write(out_unit, '(A)', advance='no') '-'
      else
         do i = 1, size(arr)
            if (i > 1) write(out_unit, '(A)', advance='no') ','
            write(out_unit, '(I0)', advance='no') arr(i)
         end do
      end if
   end subroutine write_int_field

   subroutine write_hex64_field(arr)
      real(dp), intent(in) :: arr(:)
      integer :: i
      character(len=1) :: tab
      tab = achar(9)
      write(out_unit, '(A)', advance='no') tab
      if (size(arr) == 0) then
         write(out_unit, '(A)', advance='no') '-'
      else
         do i = 1, size(arr)
            if (i > 1) write(out_unit, '(A)', advance='no') ','
            write(out_unit, '(A)', advance='no') hex64(arr(i))
         end do
      end if
   end subroutine write_hex64_field

   subroutine write_hex128_field(arr)
      real(qp), intent(in) :: arr(:)
      integer :: i
      character(len=1) :: tab
      tab = achar(9)
      write(out_unit, '(A)', advance='no') tab
      if (size(arr) == 0) then
         write(out_unit, '(A)', advance='no') '-'
      else
         do i = 1, size(arr)
            if (i > 1) write(out_unit, '(A)', advance='no') ','
            write(out_unit, '(A)', advance='no') hex128(arr(i))
         end do
      end if
   end subroutine write_hex128_field

   subroutine write_bytes_hex_field(str)
      character(len=*), intent(in) :: str
      integer :: i
      character(len=1) :: tab
      tab = achar(9)
      write(out_unit, '(A)', advance='no') tab
      if (len(str) == 0) then
         write(out_unit, '(A)', advance='no') '-'
      else
         do i = 1, len(str)
            write(out_unit, '(Z2.2)', advance='no') iachar(str(i:i))
         end do
      end if
   end subroutine write_bytes_hex_field

   subroutine slurp_unit_bytes(iu, text_out)
      integer, intent(in) :: iu
      character(len=:), allocatable, intent(out) :: text_out
      character(len=4096) :: buf
      integer :: ios, nch
      rewind(iu)
      text_out = ''
      do
         read(iu, '(A)', advance='no', size=nch, iostat=ios) buf
         if (ios == iostat_end) exit
         if (ios == iostat_eor) then
            text_out = text_out // buf(1:nch) // achar(10)
         else if (ios == 0) then
            text_out = text_out // buf(1:nch)
         else
            exit
         end if
      end do
   end subroutine slurp_unit_bytes

   subroutine write_text_to_scratch(text_in, iu)
      character(len=*), intent(in) :: text_in
      integer, intent(out) :: iu
      integer :: i, start_idx, n
      open(newunit=iu, status='scratch', form='formatted', action='readwrite')
      n = len(text_in)
      start_idx = 1
      do i = 1, n
         if (text_in(i:i) == achar(10)) then
            if (i > start_idx) then
               write(iu, '(A)') text_in(start_idx:i-1)
            else
               write(iu, '(A)') ''
            end if
            start_idx = i + 1
         end if
      end do
      if (start_idx <= n) then
         write(iu, '(A)') text_in(start_idx:n)
      end if
      rewind(iu)
   end subroutine write_text_to_scratch

end module mtx_r2_io
