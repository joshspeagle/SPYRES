! SPDX-License-Identifier: GPL-3.0-or-later
! Shared IEEE-754 hex grids, parameter tables, and TSV emission helpers for
! MESA 26.4.1 auto_diff Round-2 parity oracles.

module auto_diff_r2_common
   use, intrinsic :: iso_fortran_env, only: int64, compiler_version
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init

   implicit none

   integer, parameter :: N_SEEDS = 17
   integer, parameter :: N_RGRID = 13
   integer, parameter :: N_IGRID = 9
   integer, parameter :: N_MUPARAM = 8
   integer, parameter :: N_MBPARAM = 8
   integer, parameter :: N_BINPAIRS = 24
   integer, parameter :: N_REPAIRS = 18
   integer, parameter :: N_INPAIRS = 14

   type :: grid_data
      real(dp) :: seed_val(N_SEEDS)
      real(dp) :: rgrid(N_RGRID)
      integer :: igrid(N_IGRID)
      real(dp) :: mu_val(N_MUPARAM), mu_d1x(N_MUPARAM), mu_d2x(N_MUPARAM), mu_d3x(N_MUPARAM)
      real(dp) :: mb_val(N_MBPARAM), mb_d1x(N_MBPARAM), mb_d1y(N_MBPARAM)
      real(dp) :: mb_d2x(N_MBPARAM), mb_d1xy(N_MBPARAM), mb_d2y(N_MBPARAM)
      real(dp) :: mb_d3x(N_MBPARAM), mb_d2xy(N_MBPARAM), mb_d1xy2(N_MBPARAM), mb_d3y(N_MBPARAM)
      integer :: bin_sx(N_BINPAIRS), bin_sy(N_BINPAIRS)
      integer :: re_sx(N_REPAIRS), re_ir(N_REPAIRS)
      integer :: in_sx(N_INPAIRS), in_ii(N_INPAIRS)
   end type grid_data

contains

   function f64_from_bits(bits) result(x)
      integer(int64), intent(in) :: bits
      real(dp) :: x
      x = transfer(bits, 0.0_dp)
   end function f64_from_bits

   function hex64(x) result(s)
      real(dp), intent(in) :: x
      character(len=16) :: s
      write(s, '(Z16.16)') transfer(x, 0_int64)
   end function hex64

   subroutine init_mesa_and_grid(mesa_dir, g)
      character(len=512), intent(out) :: mesa_dir
      type(grid_data), intent(out) :: g
      integer :: ierr, k
      real(dp) :: neg_zero, sub_tiny, neg_tiny, pos_inf, neg_inf, qnan_pos, qnan_neg

      call get_environment_variable("MESA_DIR", mesa_dir)
      if (len_trim(mesa_dir) == 0) stop "MESA_DIR is not set"

      call const_init(trim(mesa_dir), ierr)
      if (ierr /= 0) stop "const_init failed"
      call math_init()

      neg_zero = f64_from_bits(int(z'8000000000000000', int64))
      sub_tiny = 5.0e-310_dp
      neg_tiny = -1.0e-308_dp
      pos_inf  = f64_from_bits(int(z'7FF0000000000000', int64))
      neg_inf  = f64_from_bits(int(z'FFF0000000000000', int64))
      qnan_pos = f64_from_bits(int(z'7FF8123456789ABC', int64))
      qnan_neg = f64_from_bits(int(z'FFF8000000000001', int64))

      g%seed_val = [ &
         0.0_dp, neg_zero, sub_tiny, neg_tiny, &
         0.5_dp, -0.5_dp, 1.0_dp, -1.0_dp, &
         2.5_dp, -2.5_dp, 50.0_dp, 1.0e300_dp, &
         -1.0e300_dp, pos_inf, neg_inf, qnan_pos, 0.25_dp ]

      g%rgrid = [ &
         0.0_dp, neg_zero, sub_tiny, neg_tiny, &
         0.5_dp, -0.5_dp, 1.0_dp, 2.5_dp, &
         -2.5_dp, 1.0e300_dp, pos_inf, neg_inf, qnan_neg ]

      g%igrid = [ -huge(0) - 1, -3, -2, -1, 0, 1, 2, 7, 1000000 ]

      g%mu_val = [ 0.0_dp, neg_zero, 1.25_dp, -2.5_dp, 1.0e150_dp, pos_inf, qnan_pos, 0.5_dp ]
      g%mu_d1x = [ 1.0_dp, -1.0_dp,  0.5_dp, -3.0_dp, 1.0e-100_dp, 0.0_dp,  2.0_dp, qnan_neg ]
      g%mu_d2x = [ 0.0_dp, neg_zero, 2.0_dp,  4.0_dp, -1.0e100_dp, neg_inf, 1.0_dp, 3.0_dp ]
      g%mu_d3x = [ 0.5_dp, -0.5_dp, -1.5_dp,  6.0_dp, 1.0e50_dp,   1.0_dp,  neg_zero, -2.0_dp ]

      g%mb_val   = [ 0.0_dp, neg_zero, 1.5_dp, -3.25_dp, 1.0e150_dp, pos_inf, qnan_pos, 0.5_dp ]
      g%mb_d1x   = [ 1.0_dp, -0.5_dp,  0.25_dp, 2.0_dp,  1.0e100_dp, 0.0_dp,  1.0_dp, qnan_neg ]
      g%mb_d1y   = [ -1.0_dp, neg_zero, 0.75_dp, -1.5_dp, -1.0e-100_dp, neg_inf, -2.0_dp, 2.0_dp ]
      g%mb_d2x   = [ 0.0_dp, 1.0_dp,  -1.25_dp, 0.5_dp,  1.0e50_dp,  1.0_dp,  0.5_dp, -1.5_dp ]
      g%mb_d1xy  = [ 0.5_dp, -1.0_dp,  2.25_dp, -0.75_dp, -1.0e50_dp, 0.0_dp, qnan_neg, 1.25_dp ]
      g%mb_d2y   = [ -0.5_dp, neg_zero, 0.125_dp, 3.0_dp, 1.0e20_dp, -1.0_dp, 1.5_dp, -0.25_dp ]
      g%mb_d3x   = [ 0.25_dp, 0.5_dp,  -0.5_dp, 1.0_dp, -1.0e10_dp, 2.0_dp,  1.0_dp, 0.5_dp ]
      g%mb_d2xy  = [ -0.25_dp, -0.5_dp, 1.0_dp, -2.0_dp, 1.0e5_dp,  -2.0_dp, 0.0_dp, 1.0_dp ]
      g%mb_d1xy2 = [ 0.125_dp, 0.25_dp, -1.5_dp, 4.0_dp, 0.5_dp,     neg_zero, -1.0_dp, -0.5_dp ]
      g%mb_d3y   = [ -0.125_dp, neg_zero, 3.0_dp, -4.0_dp, -0.5_dp,  1.0_dp,  qnan_pos, 2.5_dp ]

      ! 0-based indices in comments; Fortran uses 1-based below.
      g%bin_sx = [ 1, 1, 2, 2, 3, 5, 5, 6,  6, 7, 9,  9, 11, 12, 12, 14,  1, 14, 14, 16,  5, 16, 17, 9 ]
      g%bin_sy = [ 1, 2, 1, 2, 4, 5, 6, 5,  6, 9, 7, 10,  9,  9, 13,  1, 14, 15, 14,  5, 16, 17, 16, 3 ]

      g%re_sx  = [ 1, 2, 2, 3, 5, 6, 7, 9, 10, 12, 12, 14, 15, 1, 16, 5, 17, 2 ]
      g%re_ir  = [ 1, 1, 2, 4, 5, 6, 8, 7,  9,  8, 10, 11, 12, 11, 5, 13,  5, 13 ]

      g%in_sx  = [ 1, 2, 3, 5, 6, 7, 9, 10, 12, 14, 15, 16, 17, 9 ]
      g%in_ii  = [ 5, 5, 6, 4, 7, 8, 2,  3,  6,  5,  7,  7,  8, 1 ]
   end subroutine init_mesa_and_grid

   subroutine seed_d1(ix, lane, val_out)
      integer, intent(in) :: ix, lane
      real(dp), intent(out) :: val_out
      real(dp) :: sgn_alt, neg_zero, pos_inf, neg_inf, qnan_pos, qnan_neg
      neg_zero = f64_from_bits(int(z'8000000000000000', int64))
      pos_inf  = f64_from_bits(int(z'7FF0000000000000', int64))
      neg_inf  = f64_from_bits(int(z'FFF0000000000000', int64))
      qnan_pos = f64_from_bits(int(z'7FF8123456789ABC', int64))
      qnan_neg = f64_from_bits(int(z'FFF8000000000001', int64))

      if (mod(ix + lane, 2) == 0) then
         sgn_alt = 1.0_dp
      else
         sgn_alt = -1.0_dp
      end if

      if (ix == 17) then
         select case (mod(lane - 1, 5))
         case (0)
            val_out = qnan_pos
         case (1)
            val_out = neg_zero
         case (2)
            val_out = pos_inf
         case (3)
            val_out = neg_inf
         case default
            val_out = -0.75_dp * real(lane, dp)
         end select
      else if (ix == 2 .and. lane == 1) then
         val_out = neg_zero
      else if (ix == 14 .and. mod(lane, 3) == 0) then
         val_out = pos_inf
      else if (ix == 15 .and. mod(lane, 3) == 1) then
         val_out = neg_inf
      else if (ix == 11 .and. lane == 1) then
         val_out = 1.0e150_dp
      else if (ix == 11 .and. lane == 2) then
         val_out = -1.0e-150_dp
      else if (ix == 3 .and. mod(lane, 2) == 1) then
         val_out = sgn_alt * 1.0e-100_dp
      else
         val_out = sgn_alt * (0.375_dp * real(lane, dp) + 0.125_dp * real(ix, dp))
      end if
   end subroutine seed_d1

   function seed_ho(ix, slot) result(val_out)
      integer, intent(in) :: ix, slot
      real(dp) :: val_out
      real(dp) :: qnan_pos
      qnan_pos = f64_from_bits(int(z'7FF8123456789ABC', int64))
      if (ix == 17 .and. slot == 1) then
         val_out = qnan_pos
      else if (ix == 2 .and. slot == 1) then
         val_out = f64_from_bits(int(z'8000000000000000', int64))
      else
         val_out = ((-1.0_dp)**(ix + slot)) * (0.15_dp * real(slot, dp) + 0.05_dp * real(ix, dp))
      end if
   end function seed_ho

   subroutine emit_tsv_header(u, mesa_dir, title)
      integer, intent(in) :: u
      character(len=*), intent(in) :: mesa_dir, title
      character(len=128) :: mesa_ver, sdk_ver, git_commit
      character(len=512) :: fflags
      integer :: vu, ierr

      mesa_ver = 'r26.4.1'
      open(newunit=vu, file=trim(mesa_dir)//'/data/version_number', status='old', action='read', iostat=ierr)
      if (ierr == 0) then
         read(vu, '(A)', iostat=ierr) mesa_ver
         close(vu)
      end if
      if (index(mesa_ver, 'r') /= 1) mesa_ver = 'r' // trim(adjustl(mesa_ver))

      git_commit = 'c8c202662922a22b3efefa824473ad615c623afd'
      call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
      if (len_trim(sdk_ver) == 0) sdk_ver = 'x86_64-linux-26.6.1'
      call get_environment_variable('ORACLE_FFLAGS', fflags)
      if (len_trim(fflags) == 0) fflags = 'unknown'

      write(u, '(A)') '# ' // trim(title)
      write(u, '(A)') '# mesa_version_number=' // trim(adjustl(mesa_ver))
      write(u, '(A)') '# mesa_git_tag=26.4.1'
      write(u, '(A)') '# mesa_git_commit=' // trim(git_commit)
      write(u, '(A)') '# mesasdk_version=' // trim(adjustl(sdk_ver))
      write(u, '(A)') '# math_backend=CRMATH'
      write(u, '(A)') '# compiler=' // trim(compiler_version())
      write(u, '(A)') '# fflags=' // trim(adjustl(fflags))
   end subroutine emit_tsv_header

   subroutine emit_common_tables(u, g)
      integer, intent(in) :: u
      type(grid_data), intent(in) :: g
      integer :: i
      character(len=1) :: tab
      tab = achar(9)

      do i = 1, N_RGRID
         write(u, '(A,I0,A,A)') 'RGRID'//tab, i - 1, tab, hex64(g%rgrid(i))
      end do
      do i = 1, N_IGRID
         write(u, '(A,I0,A,I0)') 'IGRID'//tab, i - 1, tab, g%igrid(i)
      end do
      do i = 1, N_MUPARAM
         write(u, '(A,I0,4(A,A))') 'MUPARAM'//tab, i - 1, &
            tab, hex64(g%mu_val(i)), tab, hex64(g%mu_d1x(i)), &
            tab, hex64(g%mu_d2x(i)), tab, hex64(g%mu_d3x(i))
      end do
      do i = 1, N_MBPARAM
         write(u, '(A,I0,10(A,A))') 'MBPARAM'//tab, i - 1, &
            tab, hex64(g%mb_val(i)), tab, hex64(g%mb_d1x(i)), tab, hex64(g%mb_d1y(i)), &
            tab, hex64(g%mb_d2x(i)), tab, hex64(g%mb_d1xy(i)), tab, hex64(g%mb_d2y(i)), &
            tab, hex64(g%mb_d3x(i)), tab, hex64(g%mb_d2xy(i)), tab, hex64(g%mb_d1xy2(i)), tab, hex64(g%mb_d3y(i))
      end do
      do i = 1, N_BINPAIRS
         write(u, '(A,I0,2(A,I0))') 'BINPAIRS'//tab, i - 1, tab, g%bin_sx(i) - 1, tab, g%bin_sy(i) - 1
      end do
      do i = 1, N_REPAIRS
         write(u, '(A,I0,2(A,I0))') 'REPAIRS'//tab, i - 1, tab, g%re_sx(i) - 1, tab, g%re_ir(i) - 1
      end do
      do i = 1, N_INPAIRS
         write(u, '(A,I0,2(A,I0))') 'INPAIRS'//tab, i - 1, tab, g%in_sx(i) - 1, tab, g%in_ii(i) - 1
      end do
   end subroutine emit_common_tables

   subroutine write_seed_vec(u, tag, idx, vec)
      integer, intent(in) :: u, idx
      character(len=*), intent(in) :: tag
      real(dp), intent(in) :: vec(:)
      integer :: j
      character(len=1) :: tab
      tab = achar(9)
      write(u, '(A,I0)', advance='no') 'SEED'//tab//trim(tag)//tab, idx
      do j = 1, size(vec)
         write(u, '(A,A16)', advance='no') tab, hex64(vec(j))
      end do
      write(u, *)
   end subroutine write_seed_vec

   subroutine write_op1_vec(u, tag, opname, a, vec)
      integer, intent(in) :: u, a
      character(len=*), intent(in) :: tag, opname
      real(dp), intent(in) :: vec(:)
      integer :: j
      character(len=1) :: tab
      tab = achar(9)
      write(u, '(A,I0,A)', advance='no') 'OP'//tab//trim(tag)//tab//trim(opname)//tab, a, tab//'-'
      do j = 1, size(vec)
         write(u, '(A,A16)', advance='no') tab, hex64(vec(j))
      end do
      write(u, *)
   end subroutine write_op1_vec

   subroutine write_op2_vec(u, tag, opname, a, b, vec)
      integer, intent(in) :: u, a, b
      character(len=*), intent(in) :: tag, opname
      real(dp), intent(in) :: vec(:)
      integer :: j
      character(len=1) :: tab
      tab = achar(9)
      write(u, '(A,I0,A,I0)', advance='no') 'OP'//tab//trim(tag)//tab//trim(opname)//tab, a, tab, b
      do j = 1, size(vec)
         write(u, '(A,A16)', advance='no') tab, hex64(vec(j))
      end do
      write(u, *)
   end subroutine write_op2_vec

end module auto_diff_r2_common
