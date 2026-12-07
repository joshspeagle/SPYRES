! SPDX-License-Identifier: GPL-3.0-or-later
! Generate exact IEEE-754 hex oracles from MESA 26.4.1 `math_lib::pow(x, iy)`
! (`pow_i_`) covering `|iy| > 2200` convergence, underflow/overflow sign
! alternation, IEEE special values, and `i32::MAX` boundaries (#165, #1377).

program gen_math_powi_oracles
   use, intrinsic :: iso_fortran_env, only: int32, int64, compiler_version
   use const_def, only: dp
   use math_lib, only: MATH_BACKEND, math_init, pow
   implicit none

   character(len=512) :: out_path, mesa_dir, sdk_ver, mesa_ver
   integer :: unit_out, ios, i, j
   integer(int64) :: bases(20), xb, zb
   integer(int32) :: exps_mid(12), exps_huge(2), iy
   real(dp) :: x, z

   call get_command_argument(1, out_path)
   if (len_trim(out_path) == 0) out_path = 'mesa_26_4_1_powi_oracles.tsv'

   call get_environment_variable('MESA_DIR', mesa_dir)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call read_mesa_version(mesa_dir, mesa_ver)

   call math_init()

   bases(1)  = int(Z'0000000000000000', int64) ! +0.0
   bases(2)  = int(Z'8000000000000000', int64) ! -0.0
   bases(3)  = dp_to_bits(1.0_dp)
   bases(4)  = dp_to_bits(-1.0_dp)
   bases(5)  = dp_to_bits(1.0_dp + epsilon(1.0_dp))
   bases(6)  = dp_to_bits(1.0_dp - epsilon(1.0_dp))
   bases(7)  = dp_to_bits(-1.0_dp - epsilon(1.0_dp))
   bases(8)  = dp_to_bits(-1.0_dp + epsilon(1.0_dp))
   bases(9)  = dp_to_bits(0.5_dp)
   bases(10) = dp_to_bits(-0.5_dp)
   bases(11) = dp_to_bits(2.0_dp)
   bases(12) = dp_to_bits(-2.0_dp)
   bases(13) = dp_to_bits(-2.5_dp)
   bases(14) = dp_to_bits(1.0e200_dp)
   bases(15) = dp_to_bits(-1.0e200_dp)
   bases(16) = int(Z'0000000000000001', int64) ! +subnormal min
   bases(17) = int(Z'7FEFFFFFFFFFFFFF', int64) ! +max finite
   bases(18) = int(Z'7FF0000000000000', int64) ! +Inf
   bases(19) = int(Z'FFF0000000000000', int64) ! -Inf
   bases(20) = int(Z'7FF8000000000000', int64) ! +qNaN

   exps_mid = [ &
      2201_int32, -2201_int32, 2202_int32, -2202_int32, &
      5000_int32, -5000_int32, 5001_int32, -5001_int32, &
      10000_int32, -10000_int32, 100000_int32, -100000_int32 &
   ]

   exps_huge = [2147483647_int32, -2147483647_int32]

   open(newunit=unit_out, file=trim(out_path), status='replace', action='write', iostat=ios)
   if (ios /= 0) stop 'Failed to open output TSV'

   write(unit_out, '(A)') '# MESA 26.4.1 Extended pow_i_ IEEE-754 Hex Oracles (#165, #1377)'
   write(unit_out, '(A)') '# mesa_version: ' // trim(mesa_ver)
   write(unit_out, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(unit_out, '(A)') '# math_backend: ' // trim(MATH_BACKEND)
   write(unit_out, '(A)') '# compiler: ' // trim(compiler_version())
   write(unit_out, '(A)') '# mesasdk_version: ' // trim(sdk_ver)
   write(unit_out, '(A)') 'case_id' // char(9) // 'x_hex' // char(9) // 'iy' // char(9) // 'out_hex'

   do i = 1, size(bases)
      do j = 1, size(exps_mid)
         xb = bases(i)
         iy = exps_mid(j)
         x = bits_to_dp(xb)
         z = pow(x, iy)
         zb = dp_to_bits(z)
         write(unit_out, '(A,I0,A,I0,A,Z16.16,A,I0,A,Z16.16)') &
            'mid_', i, '_', j, char(9), xb, char(9), iy, char(9), zb
      end do
   end do

   ! Boundary |iy| = i32::MAX on fast/fixed-point/alternating cases
   do i = 1, size(bases)
      ! Skip near-one cases whose naive loop only saturates near 2^53 steps
      if (i >= 5 .and. i <= 8) cycle
      do j = 1, size(exps_huge)
         xb = bases(i)
         iy = exps_huge(j)
         x = bits_to_dp(xb)
         z = pow(x, iy)
         zb = dp_to_bits(z)
         write(unit_out, '(A,I0,A,I0,A,Z16.16,A,I0,A,Z16.16)') &
            'huge_', i, '_', j, char(9), xb, char(9), iy, char(9), zb
      end do
   end do

   close(unit_out)

contains

   real(dp) function bits_to_dp(b)
      integer(int64), intent(in) :: b
      bits_to_dp = transfer(b, 0.0_dp)
   end function bits_to_dp

   integer(int64) function dp_to_bits(x)
      real(dp), intent(in) :: x
      dp_to_bits = transfer(x, 0_int64)
   end function dp_to_bits

   subroutine read_mesa_version(dir, ver)
      character(len=*), intent(in) :: dir
      character(len=*), intent(out) :: ver
      integer :: u, st
      ver = 'r26.4.1'
      if (len_trim(dir) == 0) return
      open(newunit=u, file=trim(dir)//'/data/version_number', status='old', action='read', iostat=st)
      if (st == 0) then
         read(u, '(A)', iostat=st) ver
         close(u)
         if (len_trim(ver) == 0) ver = 'r26.4.1'
      end if
   end subroutine read_mesa_version

end program gen_math_powi_oracles
