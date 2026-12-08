! SPDX-License-Identifier: GPL-3.0-or-later
! Print binary64 values with the two edit descriptors of MESA 26.4.1's RSP
! map writer, add_to_map (star/private/rsp.f90:543-548):
!   write(io,'(d18.10,1x,i4)',advance='no') FASE, k
!   write(io,'(1x,d18.10)',advance='no') get_profile_val(s,map_ids(n),k)
! Each output row is: the value's IEEE-754 bits as 16 hex digits, a space,
! then exactly the bytes the two descriptors write (the i4 field holds the
! row number), ended by write(io,'(A)') as star/private/rsp.f90:549 does.
program gen_rsp_map_d18_10_oracle
   use iso_fortran_env, only: int64, real64, output_unit
   implicit none
   integer, parameter :: n = 40
   integer(int64) :: bits(n)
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
      int(z'3FF199999999999A', int64)  & ! 1.1
   ]

   do i = 1, n
      x = transfer(bits(i), x)
      write(output_unit,'(z16.16,1x)',advance='no') bits(i)
      write(output_unit,'(d18.10,1x,i4)',advance='no') x, i
      write(output_unit,'(1x,d18.10)',advance='no') x
      write(output_unit,'(A)')
   end do
end program gen_rsp_map_d18_10_oracle
