! SPDX-License-Identifier: GPL-3.0-or-later
! Formatted output of the edit descriptors MESA 26.4.1's history writers take
! from history_dbl_format, history_int_format and history_txt_format
! (binary/private/binary_history.f90:138-140, star/private/history.f90),
! written as those writers do: one value per write, advance='no'
! (binary/private/binary_history.f90:430-437).
! Each row is: a kind letter (R real, I integer, A text, L logical), the
! format index, the value (IEEE-754 bits as 16 hex digits for R, the decimal
! value for I, the item index for A and L), then the written bytes between
! '|' marks.
program gen_fortran_format_oracle
   use iso_fortran_env, only: int64, real64
   implicit none
   integer, parameter :: nrf = 37, nr = 56, nif = 21, ni = 9, naf = 6, nlf = 3
   character(len=40) :: rfmt(nrf), ifmt(nif), afmt(naf), lfmt(nlf)
   integer(int64) :: bits(nr)
   integer :: ivals(ni)
   character(len=12) :: avals(4)
   real(real64) :: x
   integer :: i, j

   rfmt = [character(len=40) :: &
      '(1pes32.16e3, 1x)', '(1pes40.16e3, 1x)', '(es12.4)', '(es12.4e3)', &
      '(es9.2)', '(e14.6)', '(e14.6e3)', '(1pe14.6)', '(-1pe14.6)', &
      '(2pe14.6)', '(e10.4)', '(d18.10)', '(en14.4)', '(en14.4e3)', &
      '(f12.4)', '(1pf12.4)', '(-2pf12.4)', '(f0.3)', '(f8.2)', '(f5.1)', &
      '(g14.6)', '(g14.6e3)', '(1pg14.6)', '(g12.3)', '(3x,es10.2,2x)', &
      '("v=",es10.2)', '(2(1x,f8.3))', '(sp,es12.4)', '(es32.16e3)', &
      '(1p,e12.4,1x)', '(z20)', '(z0)', '(o25)', '(b70)', '(t5,es12.4)', &
      '(tr2,es12.4,tl6,"#")', '(es12.4,t20)']
   ifmt = [character(len=40) :: '(i32, 1x)', '(i40, 1x)', '(i5)', '(i5.3)', &
      '(i0)', '(i2)', '(g12.4)', '(sp,i6)', '(b12)', '(b12.10)', '(o5)', &
      '(o6.4)', '(z4)', '(z6.5)', '(b0)', '(z0)', '(t3,i3)', '(tl4,i2)', &
      '(i2,tr3)', '(t2,i2,t20)', '(z4.0)']
   afmt = [character(len=40) :: '(a32, 1x)', '(a40, 1x)', '(a3)', '(a)', &
      '(2x,a8)', '(g10.3)']
   lfmt = [character(len=40) :: '(l5)', '(l1)', '(1x,l2)']

   bits = [ &
      int(z'3FF8000000000000', int64), int(z'0000000000000000', int64), &
      int(z'8000000000000000', int64), int(z'BFF8000000000000', int64), &
      int(z'3FF0000000000000', int64), int(z'BFF0000000000000', int64), &
      int(z'3FB999999999999A', int64), int(z'3FD5555555555555', int64), &
      int(z'3FE5555555555555', int64), int(z'4023FFFFFFFFA80A', int64), &
      int(z'3FEFFFFFFFFF7343', int64), int(z'4024000000000000', int64), &
      int(z'405EDD2F1A9FBE77', int64), int(z'C0FE240C9FBE76C9', int64), &
      int(z'4206FEE0E1C80000', int64), int(z'4206FEE0E2180000', int64), &
      int(z'547D42AEA2879F2E', int64), int(z'54B249AD2594C37D', int64), &
      int(z'D4B249AD2594C37D', int64), int(z'2B617F7D4ED8C33E', int64), &
      int(z'2B10000000000000', int64), int(z'2B2BFF2EE48E0530', int64), &
      int(z'A0D0284F0A00D42D', int64), int(z'7FEFFFFFFFFFFFFF', int64), &
      int(z'FFEFFFFFFFFFFFFF', int64), int(z'0010000000000000', int64), &
      int(z'000FFFFFFFFFFFFF', int64), int(z'0000000000000001', int64), &
      int(z'8000000000000001', int64), int(z'3E112E0BE826D695', int64), &
      int(z'41CDCD6500000000', int64), int(z'C1CDCD6500000000', int64), &
      int(z'7FF4000000000000', int64), int(z'7FF8000000000000', int64), &
      int(z'FFF8000000000000', int64), int(z'7FF0000000000000', int64), &
      int(z'FFF0000000000000', int64), int(z'3FF199999999999A', int64), &
      int(z'3FB9998E3B4F7E62', int64), & ! 0.09999
      int(z'3FB9999999999999', int64), & ! below 0.1
      int(z'412E847F00000000', int64), & ! 999999.5
      int(z'412E848000000000', int64), & ! 1d6
      int(z'40C81CD6C8B43958', int64), & ! 12345.678
      int(z'3FE0000000000000', int64), & ! 0.5
      int(z'BF1A36E2EB1C432D', int64), & ! -1d-4
      int(z'3FA999999999999A', int64), & ! 0.05
      int(z'3FEE666666666666', int64), & ! 0.95
      int(z'4023FFFFF79C842A', int64), & ! 9.9999996
      int(z'3FB9998E1A1E5B3D', int64), & ! ~0.0999990
      int(z'408F3FFFFFFFFFFF', int64), & ! just below 1000
      int(z'408F400000000000', int64), & ! 1000
      int(z'C08F380000000000', int64), & ! -999
      int(z'3F50624DD2F1A9FC', int64), & ! 1d-3
      int(z'4059000000000000', int64), & ! 100
      int(z'3FF0000000000001', int64), & ! next after 1
      int(z'C000000000000000', int64)  & ! -2
   ]
   ivals = [0, 1, -1, 7, 123, -123, 99999, -99999, 2147483647]
   avals = [character(len=12) :: 'model_number', 'ab', '"r26.4.1"', '']

   do j = 1, nrf
      do i = 1, nr
         x = transfer(bits(i), x)
         write(*, '(a,1x,i0,1x,z16.16,1x,a)', advance='no') 'R', j, bits(i), '|'
         write(*, rfmt(j), advance='no') x
         write(*, '(a)') '|'
      end do
   end do
   do j = 1, nif
      do i = 1, ni
         write(*, '(a,1x,i0,1x,i0,1x,a)', advance='no') 'I', j, ivals(i), '|'
         write(*, ifmt(j), advance='no') ivals(i)
         write(*, '(a)') '|'
      end do
   end do
   do j = 1, naf
      do i = 1, 4
         write(*, '(a,1x,i0,1x,i0,1x,a)', advance='no') 'A', j, i, '|'
         write(*, afmt(j), advance='no') trim(avals(i))
         write(*, '(a)') '|'
      end do
   end do
   do j = 1, nlf
      do i = 1, 2
         write(*, '(a,1x,i0,1x,i0,1x,a)', advance='no') 'L', j, i, '|'
         write(*, lfmt(j), advance='no') (i == 1)
         write(*, '(a)') '|'
      end do
   end do
end program gen_fortran_format_oracle
