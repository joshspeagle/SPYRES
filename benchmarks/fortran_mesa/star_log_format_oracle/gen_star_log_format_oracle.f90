! SPDX-License-Identifier: GPL-3.0-or-later
! Print values with the default column formats of MESA 26.4.1's star history
! and profile writers (star/defaults/controls.defaults:
! star_history_dbl_format = profile_dbl_format = '(1pes40.16e3, 1x)',
! *_int_format = '(i40, 1x)', *_txt_format = '(a40, 1x)'), as do_val,
! do_int_val, do_name (star/private/history.f90:584-595, 1166-1187) and
! do_val, do_integer, do_string, do_col (star/private/profile.f90:724-904)
! write them with advance='no'.
! Rows: 'D' + the value's IEEE-754 bits as 16 hex digits + one blank + the
! dbl bytes; 'I' + the integer in decimal + one blank + the int bytes;
! 'A' + the string length (i3) + one blank + the txt bytes. Each row ends
! with write(io,'(A)').
program gen_star_log_format_oracle
   use iso_fortran_env, only: int64, real64, int32, output_unit
   implicit none
   integer, parameter :: n = 46
   integer(int64) :: bits(n)
   integer(int32) :: ints(7)
   character(len=60) :: strs(6)
   real(real64) :: x
   integer :: i

   bits = [ &
      int(z'3FF8000000000000', int64), & ! 1.5
      int(z'0000000000000000', int64), & ! +0
      int(z'8000000000000000', int64), & ! -0 (-fno-sign-zero)
      int(z'BFF8000000000000', int64), & ! -1.5
      int(z'3FF0000000000000', int64), & ! 1
      int(z'BFF0000000000000', int64), & ! -1
      int(z'3FB999999999999A', int64), & ! 0.1
      int(z'3FD5555555555555', int64), & ! 1/3
      int(z'3FE5555555555555', int64), & ! 2/3
      int(z'4023FFFFFFFFA80A', int64), & ! 9.99999999996, rounds up to 10
      int(z'3FEFFFFFFFFF7343', int64), & ! 0.999999999996, rounds up to 1
      int(z'4024000000000000', int64), & ! 10
      int(z'405EDD2F1A9FBE77', int64), & ! 123.456
      int(z'C0FE240C9FBE76C9', int64), & ! -123456.789
      int(z'4206FEE0E1C80000', int64), & ! 12345678905, a decimal tie
      int(z'4206FEE0E2180000', int64), & ! 12345678915, a decimal tie
      int(z'547D42AEA2879F2E', int64), & ! 1d99
      int(z'54B249AD2594C37D', int64), & ! 1d100
      int(z'D4B249AD2594C37D', int64), & ! -1d100
      int(z'2B617F7D4ED8C33E', int64), & ! 1d-99
      int(z'2B617F7D4ED8C33D', int64), & ! next double below 1d-99
      int(z'2B10000000000000', int64), & ! 2**-334
      int(z'2B2BFF2EE48E0530', int64), & ! 1d-100
      int(z'A0D0284F0A00D42D', int64), & ! -1.234d-150
      int(z'7FEFFFFFFFFFFFFF', int64), & ! huge
      int(z'FFEFFFFFFFFFFFFF', int64), & ! -huge
      int(z'0010000000000000', int64), & ! tiny (smallest normal)
      int(z'000FFFFFFFFFFFFF', int64), & ! largest subnormal
      int(z'0000000000000001', int64), & ! smallest subnormal
      int(z'8000000000000001', int64), & ! -smallest subnormal
      int(z'0000000000000400', int64), & ! a subnormal
      int(z'3E112E0BE826D695', int64), & ! 1d-9
      int(z'41CDCD6500000000', int64), & ! 1d9
      int(z'C1CDCD6500000000', int64), & ! -1d9
      int(z'7FF4000000000000', int64), & ! signalling NaN of -finit-real=snan
      int(z'7FF8000000000000', int64), & ! quiet NaN
      int(z'FFF8000000000000', int64), & ! negative quiet NaN
      int(z'7FF0000000000000', int64), & ! +Infinity
      int(z'FFF0000000000000', int64), & ! -Infinity
      int(z'3FF199999999999A', int64), & ! 1.1
      int(z'3FF0000000000001', int64), & ! 1 + ulp: 17th digit
      int(z'3FEFFFFFFFFFFFFF', int64), & ! 1 - ulp/2
      int(z'4340000000000001', int64), & ! 2**53 + 2: exact integer, 17 digits
      int(z'3E7AD7F29ABCAF48', int64), & ! 1d-7
      int(z'C3ABC16D674EC800', int64), & ! -1d18
      int(z'4415AF1D78B58C40', int64)  & ! 1d20
   ]

   ints = [0, 1, -1, 123456789, -2147483647, 2147483647, -99999999]
   strs(1) = 'model_number'
   strs(2) = 'a'
   strs(3) = '1234567890123456789012345678901234567890'
   strs(4) = '12345678901234567890123456789012345678901'
   strs(5) = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
   strs(6) = '"r26.4.1"'

   do i = 1, n
      x = transfer(bits(i), x)
      write(output_unit,'(a,z16.16,1x)',advance='no') 'D', bits(i)
      write(output_unit,'(1pes40.16e3, 1x)',advance='no') x
      write(output_unit,'(A)')
   end do
   do i = 1, size(ints)
      write(output_unit,'(a,i0,1x)',advance='no') 'I', ints(i)
      write(output_unit,'(i40, 1x)',advance='no') ints(i)
      write(output_unit,'(A)')
   end do
   do i = 1, size(strs)
      write(output_unit,'(a,i3.3,1x)',advance='no') 'A', len_trim(strs(i))
      write(output_unit,'(a40, 1x)',advance='no') trim(strs(i))
      write(output_unit,'(A)')
   end do
end program gen_star_log_format_oracle
