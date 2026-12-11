! SPDX-License-Identifier: GPL-3.0-or-later
! Print binary64 values with the numeric edit descriptors MESA 26.4.1 uses
! in the RSP linear-analysis and work-integral text files:
!   e15.8, e15.6  LINA_work<J>.data, LINA_eigen<J>.data
!                 (star/private/rsp_lina.f90:1096-1100,1101,1137-1142)
!   e16.5         LINA_period_growth.data (star/private/rsp_build.f90:240-243)
!   d16.10, F7.4  work integral file (star/private/rsp.f90:891-894)
! Each row is the value's IEEE-754 bits as 16 hex digits, a space, then the
! five fields, each followed by '|'.
program gen_rsp_lina_format_oracle
   use iso_fortran_env, only: int64, real64
   implicit none
   integer, parameter :: n = 46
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
      int(z'3FF199999999999A', int64), & ! 1.1
      int(z'3F1A36E2EB1C432D', int64), & ! 1d-4, F7.4 rounds to 0.0001
      int(z'BEE4F8B588E368F1', int64), & ! -1d-5, F7.4 rounds to zero
      int(z'40C81CD6E631F8A1', int64), & ! 12345.678, overflows F7.4
      int(z'403E1E00D1B71759', int64), & ! 30.1172, a typical log10(sum dm)
      int(z'3FEFFFFDE7210BE9', int64), & ! 0.9999990, e15.6 carry
      int(z'3FEFFFFF583A53B9', int64)  & ! 0.99999990, e15.8 carry
   ]

   do i = 1, n
      x = transfer(bits(i), x)
      write(*,'(z16.16,1x,e15.8,a,e15.6,a,e16.5,a,d16.10,a,F7.4,a)') &
         bits(i), x, '|', x, '|', x, '|', x, '|', x, '|'
   end do
end program gen_rsp_lina_format_oracle
