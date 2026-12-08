! SPDX-License-Identifier: GPL-3.0-or-later
! Standalone module wrapper for MESA public mtx/public/mtx_solve_routines.inc
! so all 21 include routines compile without symbol collision against my_lapack95.

module mtx_solve_inc_mod

   use const_def, only: dp
   implicit none

contains

   include 'mtx_solve_routines.inc'
   include 'mtx_tridiag_decsol.dek'

end module mtx_solve_inc_mod
