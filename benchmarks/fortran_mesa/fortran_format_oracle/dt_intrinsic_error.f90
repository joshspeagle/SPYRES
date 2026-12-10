! SPDX-License-Identifier: GPL-3.0-or-later
! A DT edit descriptor receiving an intrinsic-type item. The format is a
! runtime string, as history_dbl_format is (binary/private/binary_history.f90:
! 138-140, 430-437), so gfortran accepts it at compile time and libgfortran
! stops at run time. The kind of the item is the first command-line argument
! (r real, i integer, a character); the runtime error goes to stderr.
program dt_intrinsic_error
   implicit none
   character(len=40) :: fmt
   character(len=1) :: kind
   double precision :: x
   integer :: i
   x = 1.5d0
   i = 3
   fmt = '(dt''x''(1,2))'
   call get_command_argument(1, kind)
   select case (kind)
   case ('i')
      write(*, fmt, advance='no') i
   case ('a')
      write(*, fmt, advance='no') 'a'
   case default
      write(*, fmt, advance='no') x
   end select
end program dt_intrinsic_error
