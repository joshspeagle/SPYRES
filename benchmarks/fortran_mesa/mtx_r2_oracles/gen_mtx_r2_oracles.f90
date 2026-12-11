! SPDX-License-Identifier: GPL-3.0-or-later
! MESA 26.4.1 Phase B Round 2-A grid oracle driver for module mtx (#1528).

program gen_mtx_r2_oracles

   use mtx_r2_io
   use mtx_r2_cases_a
   use mtx_r2_cases_b
   use mtx_r2_cases_c
   implicit none

   character(len=512) :: out_path
   integer :: argc

   argc = command_argument_count()
   if (argc < 1) then
      out_path = 'mesa_26_4_1_mtx_r2_oracles.tsv'
   else
      call get_command_argument(1, out_path)
   end if

   call write_tsv_header(trim(out_path))
   call run_all_cases_a()
   call run_all_cases_b()
   call run_all_cases_c()
   call close_tsv()

end program gen_mtx_r2_oracles
