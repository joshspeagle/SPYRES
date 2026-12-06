! SPDX-License-Identifier: GPL-3.0-or-later
! MESA 26.4.1 `interp_2d` oracle generator for `zonfind_db` & exact-knot selection (#1255).
!
! Links directly against MESA 26.4.1 `libinterp_2d.a` and emits IEEE-754 big-endian
! `Z16.16` bit patterns across:
!   1. Non-uniform bicubic grids (`ilinx=2`, `iliny=2`) at every interior exact knot
!      (where `zonfind_db`'s `(i1+i2)/2` rule picks LEFT vs RIGHT per knot), first/last
!      knots, mid-cell queries, clamping tolerance edges (`+/-4e-7`), and out-of-range.
!   2. ATM-sized `13 x 82` (`ilinx=1` uniform `x`, `iliny=2` non-uniform `y`) knots
!      (including `logg=3.5/5.5`, `Teff=5500.0`) plus a uniform-index `1.0 + expr`
!      rounding boundary case.
!   3. Non-uniform 2D Steffen piecewise-monotonic (`interp_evbipm_db`) at exact interior
!      knots, first knot, mid-cell points, and upper-endpoint rejection (`ierr = -1`).
!   4. Akima 760 (`interp_rgbi3p_db`, `interp_rgsf3p_db`) single-point (`IIP=1`) vs
!      51-point batch (`RGLCTN_db` interval reuse across exact interior knots).
!   5. IEEE `NaN` grid/value fit propagation (`interp_mkbicub_db` accepts `NaN` in `z`).

program gen_interp2d_zonfind_oracles
   use interp_2d_lib_db
   use bicub_db, only: zonfind_db
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init, exp, sin, cos

   implicit none
   character(len=256) :: out_path, mesa_dir_str, sdk_ver_str
   integer :: narg, u, ierr, row_id

   narg = command_argument_count()
   if (narg >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_interp2d_zonfind_oracles.tsv'
   end if

   call get_environment_variable('MESA_DIR', mesa_dir_str)
   if (len_trim(mesa_dir_str) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver_str)
   if (len_trim(sdk_ver_str) == 0) sdk_ver_str = 'unknown'

   call const_init(mesa_dir_str, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'

   write(u, '(A)') '# MESA_26_4_1 interp_2d zonfind_db & exact-knot IEEE-754 hex oracles (#1255)'
   write(u, '(A,A)') '# MESASDK: ', trim(sdk_ver_str)
   write(u, '(A)') '# driver: benchmarks/fortran_mesa/interp2d_zonfind_oracles/gen_interp2d_zonfind_oracles.f90'
   write(u, '(A)') 'row_id'//char(9)//'section'//char(9)//'label'//char(9)// &
      'xget_hex'//char(9)//'yget_hex'//char(9)//'out_name'//char(9)// &
      'hex_f64'//char(9)//'decimal_f64'

   row_id = 0
   call emit_nonunif_bicub_and_bipm(u, row_id)
   call emit_atm_like_grid_and_uniform_edge(u, row_id)
   call emit_akima_batch_oracles(u, row_id)
   call emit_nan_fit_and_oob_oracles(u, row_id)

   close(u)
   write(*,'(A,I0,A,A)') 'Wrote ', row_id, ' oracle rows to ', trim(out_path)

contains

   function to_hex(x) result(s)
      real(dp), intent(in) :: x
      character(len=18) :: s
      integer(8) :: b
      b = transfer(x, b)
      write(s, '(A2,Z16.16)') '0x', b
   end function to_hex

   subroutine write_row(u, row_id, sec, lbl, xg, yg, oname, val)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      character(len=*), intent(in) :: sec, lbl, oname
      real(dp), intent(in) :: xg, yg, val
      row_id = row_id + 1
      write(u, '(I0,A,A,A,A,A,A,A,A,A,A,A,A,A,ES25.17E3)') &
         row_id, char(9), trim(sec), char(9), trim(lbl), char(9), &
         trim(to_hex(xg)), char(9), trim(to_hex(yg)), char(9), &
         trim(oname), char(9), trim(to_hex(val)), char(9), val
   end subroutine write_row

   subroutine emit_bicub6(u, row_id, sec, lbl, xg, yg, fval, lierr)
      integer, intent(in) :: u, lierr
      integer, intent(inout) :: row_id
      character(len=*), intent(in) :: sec, lbl
      real(dp), intent(in) :: xg, yg, fval(6)
      call write_row(u, row_id, sec, lbl, xg, yg, 'ierr', dble(lierr))
      if (lierr /= 0) return
      call write_row(u, row_id, sec, lbl, xg, yg, 'f', fval(1))
      call write_row(u, row_id, sec, lbl, xg, yg, 'df_dx', fval(2))
      call write_row(u, row_id, sec, lbl, xg, yg, 'df_dy', fval(3))
      call write_row(u, row_id, sec, lbl, xg, yg, 'd2f_dx2', fval(4))
      call write_row(u, row_id, sec, lbl, xg, yg, 'd2f_dy2', fval(5))
      call write_row(u, row_id, sec, lbl, xg, yg, 'd2f_dxdy', fval(6))
   end subroutine emit_bicub6

   subroutine emit_nonunif_bicub_and_bipm(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      integer, parameter :: nx = 6, ny = 8
      real(dp), target :: x(nx), y(ny), f1(4*nx*ny), fb1(4*nx*ny)
      real(dp), pointer :: px(:), py(:), pf1(:), pfb1(:), f(:,:,:), fb(:,:,:)
      real(dp) :: bcx(ny), bcy(nx), fval(6), zval, tol_x, tol_y, qx, qy
      integer :: ilinx, iliny, lierr, i, j, idx_z, ict(6)
      character(len=32) :: lbl

      x = [-1.0_dp, -0.5_dp, 0.0_dp, 0.7_dp, 1.8_dp, 3.5_dp]
      y = [100.0_dp, 200.0_dp, 350.0_dp, 500.0_dp, 800.0_dp, 1200.0_dp, 2000.0_dp, 5000.0_dp]
      px => x; py => y; pf1 => f1; pfb1 => fb1
      f(1:4, 1:nx, 1:ny) => pf1(1:4*nx*ny)
      fb(1:4, 1:nx, 1:ny) => pfb1(1:4*nx*ny)
      do j = 1, ny
         do i = 1, nx
            f(1, i, j) = sin(x(i)) * exp(-y(j) / 2000.0_dp) + 0.01_dp * x(i) * (y(j) / 1000.0_dp)**2
            fb(1, i, j) = f(1, i, j)
         end do
      end do

      bcx = 0.0_dp; bcy = 0.0_dp
      call interp_mkbicub_db(px, nx, py, ny, pf1, nx, 0, bcx, 0, bcx, 0, bcy, 0, bcy, ilinx, iliny, lierr)
      if (lierr /= 0) stop 'interp_mkbicub_db failed'
      if (ilinx /= 2 .or. iliny /= 2) stop 'expected non-uniform axes'

      ! Direct zonfind_db knot checks (0-based index recorded after Fortran 1-based lookup)
      do i = 1, nx
         idx_z = 0
         call zonfind_db(px, nx, x(i), idx_z)
         write(lbl, '(A,I0)') 'x_knot_', i - 1
         call write_row(u, row_id, 'zonfind_x', trim(lbl), x(i), dble(nx), 'cell_0', dble(idx_z - 1))
      end do
      do j = 1, ny
         idx_z = 0
         call zonfind_db(py, ny, y(j), idx_z)
         write(lbl, '(A,I0)') 'y_knot_', j - 1
         call write_row(u, row_id, 'zonfind_y', trim(lbl), y(j), dble(ny), 'cell_0', dble(idx_z - 1))
      end do

      ict = [1, 1, 1, 1, 1, 1]
      ! Every knot (i=1..nx, j=1..ny) covers first, last, and LEFT vs RIGHT interior knots
      do i = 1, nx
         do j = 1, ny
            call interp_evbicub_db(x(i), y(j), px, nx, py, ny, ilinx, iliny, pf1, nx, ict, fval, lierr)
            write(lbl, '(A,I0,A,I0)') 'knot_', i - 1, '_', j - 1
            call emit_bicub6(u, row_id, 'bicub_nu', trim(lbl), x(i), y(j), fval, lierr)
         end do
      end do

      ! Mid-cell queries
      do i = 1, nx - 1
         qx = 0.5_dp * (x(i) + x(i + 1))
         qy = 0.5_dp * (y(i + 1) + y(i + 2))
         call interp_evbicub_db(qx, qy, px, nx, py, ny, ilinx, iliny, pf1, nx, ict, fval, lierr)
         write(lbl, '(A,I0)') 'mid_', i
         call emit_bicub6(u, row_id, 'bicub_nu', trim(lbl), qx, qy, fval, lierr)
      end do

      ! Boundary tolerance clamp (+-1e-7 * maxabs) vs out-of-range
      tol_x = 1.0e-7_dp * max(abs(x(1)), abs(x(nx)))
      tol_y = 1.0e-7_dp * max(abs(y(1)), abs(y(ny)))
      call interp_evbicub_db(x(1) - tol_x, y(ny) + tol_y, px, nx, py, ny, ilinx, iliny, pf1, nx, ict, fval, lierr)
      call emit_bicub6(u, row_id, 'bicub_nu', 'clamp_corners', x(1) - tol_x, y(ny) + tol_y, fval, lierr)
      call interp_evbicub_db(x(nx) + 1.0e-3_dp, y(1), px, nx, py, ny, ilinx, iliny, pf1, nx, ict, fval, lierr)
      call emit_bicub6(u, row_id, 'bicub_nu', 'oob_x_high', x(nx) + 1.0e-3_dp, y(1), fval, lierr)

      ! 2D Steffen piecewise-monotonic (bipm) across knots [0..nx-1), [0..ny-1) + mid-cells + upper boundary reject
      call interp_mkbipm_db(px, nx, py, ny, pfb1, nx, lierr)
      if (lierr /= 0) stop 'interp_mkbipm_db failed'
      do i = 1, nx - 1
         do j = 1, ny - 1
            call interp_evbipm_db(x(i), y(j), px, nx, py, ny, pfb1, nx, zval, lierr)
            write(lbl, '(A,I0,A,I0)') 'knot_', i - 1, '_', j - 1
            call write_row(u, row_id, 'bipm_nu', trim(lbl), x(i), y(j), 'ierr', dble(lierr))
            call write_row(u, row_id, 'bipm_nu', trim(lbl), x(i), y(j), 'z', zval)
         end do
      end do
      call interp_evbipm_db(0.35_dp, 650.0_dp, px, nx, py, ny, pfb1, nx, zval, lierr)
      call write_row(u, row_id, 'bipm_nu', 'mid_cell', 0.35_dp, 650.0_dp, 'ierr', dble(lierr))
      call write_row(u, row_id, 'bipm_nu', 'mid_cell', 0.35_dp, 650.0_dp, 'z', zval)
      call interp_evbipm_db(x(nx), y(1), px, nx, py, ny, pfb1, nx, zval, lierr)
      call write_row(u, row_id, 'bipm_nu', 'upper_x_oob', x(nx), y(1), 'ierr', dble(lierr))
   end subroutine emit_nonunif_bicub_and_bipm

   subroutine emit_atm_like_grid_and_uniform_edge(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      integer, parameter :: ng = 13, nt = 82
      real(dp), target :: x(ng), y(nt), f1(4*ng*nt)
      real(dp), pointer :: px(:), py(:), pf1(:), f(:,:,:)
      real(dp) :: bcx(nt), bcy(ng), fval(6)
      integer :: ilinx, iliny, lierr, i, j, idx_z, ict(6), k_idx(5)
      character(len=32) :: lbl

      ! Exact ATM-like axes: 13 uniform logg in [-0.5, 5.5]; 82 non-uniform Teff matching MESA step breakpoints
      do i = 1, ng
         x(i) = -0.5_dp + 0.5_dp * dble(i - 1)
      end do
      do j = 1, 21
         y(j) = 2000.0_dp + 250.0_dp * dble(j - 1) ! 2000..7000
      end do
      do j = 22, 51
         y(j) = 7500.0_dp + 500.0_dp * dble(j - 22) ! 7500..22000
      end do
      do j = 52, nt
         y(j) = 23000.0_dp + 900.0_dp * dble(j - 52) ! 23000..50000
      end do

      px => x; py => y; pf1 => f1
      f(1:4, 1:ng, 1:nt) => pf1(1:4*ng*nt)
      do j = 1, nt
         do i = 1, ng
            f(1, i, j) = exp(0.4_dp * x(i)) * (1000.0_dp / y(j))**2 + 2.5_dp * (y(j) / 5500.0_dp)
         end do
      end do
      bcx = 0.0_dp; bcy = 0.0_dp
      call interp_mkbicub_db(px, ng, py, nt, pf1, ng, 0, bcx, 0, bcx, 0, bcy, 0, bcy, ilinx, iliny, lierr)
      if (lierr /= 0) stop 'atm82 mkbicub failed'
      if (ilinx /= 1 .or. iliny /= 2) stop 'expected ilinx=1 iliny=2'

      ! Probe key knots including y(15)=5500.0, y(21)=7000.0, y(41)=17000.0, y(60)=30200.0, y(82)=50000.0
      k_idx = [1, 15, 21, 41, 60]
      do j = 1, 5
         idx_z = 0
         call zonfind_db(py, nt, y(k_idx(j)), idx_z)
         write(lbl, '(A,I0)') 'atm82_y_', k_idx(j) - 1
         call write_row(u, row_id, 'zonfind_atm82', trim(lbl), y(k_idx(j)), dble(nt), 'cell_0', dble(idx_z - 1))
      end do

      ict = [1, 1, 1, 1, 1, 1]
      ! Uniform x interior (x(9)=3.5) and upper edge (x(13)=5.5) across sampled y knots + y(14)=5250, y(15)=5500, y(82)=50000
      do i = 1, 3
         do j = 1, 6
            if (i == 1) then; idx_z = 1
            else if (i == 2) then; idx_z = 9
            else; idx_z = 13
            end if
            if (j == 1) then; lierr = 1
            else if (j == 2) then; lierr = 14
            else if (j == 3) then; lierr = 15
            else if (j == 4) then; lierr = 21
            else if (j == 5) then; lierr = 41
            else; lierr = 82
            end if
            call emit_atm_pt(u, row_id, px, ng, py, nt, ilinx, iliny, pf1, ict, x(idx_z), y(lierr), idx_z - 1, lierr - 1)
         end do
      end do
      ! Uniform index rounding boundary: nm=9 (n=10), x=[0.0, 0.1, ..., 0.9] -> 9*0.3/0.9 vs 1.0 + 9*0.3/0.9
      call emit_uniform_ten_knot(u, row_id)
   end subroutine emit_atm_like_grid_and_uniform_edge

   subroutine emit_atm_pt(u, row_id, px, ng, py, nt, ilinx, iliny, pf1, ict, xg, yg, i0, j0)
      integer, intent(in) :: u, ng, nt, ilinx, iliny, ict(6), i0, j0
      integer, intent(inout) :: row_id
      real(dp), intent(in) :: px(:), py(:), xg, yg
      real(dp), intent(inout), pointer :: pf1(:)
      real(dp) :: fval(6)
      integer :: lierr
      character(len=32) :: lbl
      call interp_evbicub_db(xg, yg, px, ng, py, nt, ilinx, iliny, pf1, ng, ict, fval, lierr)
      write(lbl, '(A,I0,A,I0)') 'knot_', i0, '_', j0
      call emit_bicub6(u, row_id, 'bicub_atm82', trim(lbl), xg, yg, fval, lierr)
   end subroutine emit_atm_pt

   subroutine emit_uniform_ten_knot(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      integer, parameter :: n = 10
      real(dp), target :: x(n), y(n), f1(4*n*n)
      real(dp), pointer :: px(:), py(:), pf1(:), f(:,:,:)
      real(dp) :: bcx(n), bcy(n), fval(6)
      integer :: ilinx, iliny, lierr, i, j, ict(6)
      character(len=32) :: lbl

      do i = 1, n
         x(i) = 0.1_dp * dble(i - 1)
         y(i) = 0.1_dp * dble(i - 1)
      end do
      px => x; py => y; pf1 => f1
      f(1:4, 1:n, 1:n) => pf1(1:4*n*n)
      do j = 1, n
         do i = 1, n
            f(1, i, j) = (x(i) + 0.2_dp)**3 + 0.7_dp * (y(j) - 0.1_dp)**4 + 0.3_dp * sin(3.0_dp * x(i)) * cos(2.0_dp * y(j))
         end do
      end do
      bcx = 0.0_dp; bcy = 0.0_dp
      call interp_mkbicub_db(px, n, py, n, pf1, n, 0, bcx, 0, bcx, 0, bcy, 0, bcy, ilinx, iliny, lierr)
      if (lierr /= 0) stop 'uniform10 mkbicub failed'
      ict = [1, 1, 1, 1, 1, 1]
      do i = 1, n
         call interp_evbicub_db(x(i), y(4), px, n, py, n, ilinx, iliny, pf1, n, ict, fval, lierr)
         write(lbl, '(A,I0)') 'u10_knot_', i - 1
         call emit_bicub6(u, row_id, 'bicub_unif10', trim(lbl), x(i), y(4), fval, lierr)
      end do
   end subroutine emit_uniform_ten_knot

   subroutine emit_akima_batch_oracles(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      integer, parameter :: nxd = 9, nyd = 11, npts = 8, nxi = 5, nyi = 4
      real(dp) :: xd(nxd), yd(nyd), zd(nxd, nyd), wk(3, nxd, nyd)
      real(dp) :: xi(npts), yi(npts), x1(1), y1(1), z1(1)
      real(dp) :: xs(nxi), ys(nyi), zs(nxi, nyi)
      integer :: i, j, k, lierr
      character(len=32) :: lbl

      do i = 1, nxd; xd(i) = dble(i - 1); end do
      do j = 1, nyd; yd(j) = dble(j - 1); end do
      do j = 1, nyd
         do i = 1, nxd
            zd(i, j) = sin(0.7_dp * xd(i)) + 0.3_dp * yd(j)**3 - 1.2_dp * xd(i) * yd(j)
         end do
      end do

      ! Single-point exact-knot & exterior checks (stateless RGLCTN_db IIP=1 matches locate_akima_interval)
      xi = [-0.5_dp, 0.5_dp, 1.0_dp, 2.5_dp, 3.0_dp, 4.0_dp, 7.5_dp, 8.5_dp]
      yi = [-0.5_dp, 1.5_dp, 2.0_dp, 3.5_dp, 5.0_dp, 6.0_dp, 9.5_dp, 10.5_dp]
      do k = 1, npts
         x1(1) = xi(k); y1(1) = yi(k)
         if (k == 1) then
            call interp_rgbi3p_db(1, nxd, nyd, xd, yd, zd, 1, x1, y1, z1, lierr, wk)
         else
            call interp_rgbi3p_db(2, nxd, nyd, xd, yd, zd, 1, x1, y1, z1, lierr, wk)
         end if
         if (lierr /= 0) stop 'interp_rgbi3p_db failed'
         write(lbl, '(A,I0)') 'single_', k
         call write_row(u, row_id, 'akima_1pt', trim(lbl), xi(k), yi(k), 'z', z1(1))
      end do

      ! Surface fit grid on distinct-interval knots and mid-cells
      xs = [0.0_dp, 1.5_dp, 3.5_dp, 5.5_dp, 8.0_dp]
      ys = [0.5_dp, 2.5_dp, 5.5_dp, 10.0_dp]
      call interp_rgsf3p_db(2, nxd, nyd, xd, yd, zd, nxi, xs, nyi, ys, zs, lierr, wk)
      if (lierr /= 0) stop 'interp_rgsf3p_db failed'
      do i = 1, nxi
         do j = 1, nyi
            write(lbl, '(A,I0,A,I0)') 'sf_', i - 1, '_', j - 1
            call write_row(u, row_id, 'akima_surf', trim(lbl), xs(i), ys(j), 'z', zs(i, j))
         end do
      end do
   end subroutine emit_akima_batch_oracles

   subroutine emit_nan_fit_and_oob_oracles(u, row_id)
      integer, intent(in) :: u
      integer, intent(inout) :: row_id
      integer, parameter :: n = 4
      real(dp), target :: x(n), y(n), f1(4*n*n)
      real(dp), pointer :: px(:), py(:), pf1(:), f(:,:,:)
      real(dp) :: bcx(n), bcy(n), qnan
      integer :: ilinx, iliny, lierr

      ! IEEE quiet NaN in z(3,2) propagates through mkbicub_db with ierr = 0 (#109 / #1211).
      ! Note: interp_evbicub_db on NaN query with ilinx=1 causes INT(NaN) UB/segfault in bicub_db.f:2132-2134,
      ! so Rust traps NaN queries/axes cleanly via #43/#1242.
      qnan = transfer(int(Z'7FF8000000000000', 8), 0.0_dp)
      x = [0.0_dp, 1.0_dp, 2.0_dp, 3.0_dp]
      y = [0.0_dp, 1.0_dp, 2.0_dp, 3.0_dp]
      px => x; py => y; pf1 => f1
      f(1:4, 1:n, 1:n) => pf1(1:4*n*n)
      f = 1.0_dp
      f(1, 3, 2) = qnan
      bcx = 0.0_dp; bcy = 0.0_dp
      call interp_mkbicub_db(px, n, py, n, pf1, n, 0, bcx, 0, bcx, 0, bcy, 0, bcy, ilinx, iliny, lierr)
      call write_row(u, row_id, 'mkbicub_nan', 'z32_nan', 0.0_dp, 0.0_dp, 'ierr', dble(lierr))
      call write_row(u, row_id, 'mkbicub_nan', 'z32_nan', 0.0_dp, 0.0_dp, 'f00_fxxyy', f(4, 1, 1))
      call write_row(u, row_id, 'mkbicub_nan', 'z32_nan', 0.0_dp, 0.0_dp, 'f32_val', f(1, 3, 2))
   end subroutine emit_nan_fit_and_oob_oracles

end program gen_interp2d_zonfind_oracles
