! SPDX-License-Identifier: GPL-3.0-or-later
! Standalone module wrapper for MESA mtx/public/mtx_solve_routines.inc.

module mtx_solve_inc_mod

   use const_def, only: dp
   implicit none

contains

   include 'mtx_solve_routines.inc'

end module mtx_solve_inc_mod
