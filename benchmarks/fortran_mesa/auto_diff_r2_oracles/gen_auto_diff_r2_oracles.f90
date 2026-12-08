! SPDX-License-Identifier: GPL-3.0-or-later
! MESA 26.4.1 auto_diff Round-2 IEEE-754 hex oracle driver.

program gen_auto_diff_r2_oracles
   use auto_diff_r2_common
   implicit none
   character(len=512) :: out_path, mesa_dir
   type(grid_data) :: g
   integer :: u, narg

   narg = command_argument_count()
   if (narg < 1) then
      out_path = 'mesa_26_4_1_auto_diff_r2_oracles.tsv'
   else
      call get_command_argument(1, out_path)
   end if

   call init_mesa_and_grid(mesa_dir, g)
   open(newunit=u, file=trim(out_path), status='replace', action='write')
   call emit_tsv_header(u, mesa_dir, 'SPYRES upstream Fortran MESA 26.4.1 auto_diff Round-2 hex oracles')
   write(u, '(A)') '# schema_seed: SEED<TAB>type<TAB>seed_id<TAB>val_hex<TAB>deriv_hexes'
   write(u, '(A)') '# schema_op: OP<TAB>type<TAB>op<TAB>arg_a<TAB>arg_b<TAB>val_hex<TAB>deriv_hexes'
   write(u, '(A)') '# schema_cmp: CMP<TAB>type<TAB>op<TAB>bits_matrix'
   write(u, '(A)') '# schema_sup: SUP<TAB>op<TAB>arg_a<TAB>arg_b<TAB>out_hex'
   call emit_common_tables(u, g)
   call emit_support(u, g)
   call emit_1var_o1(u, g)
   call emit_2var_o1(u, g)
   call emit_4var_o1(u, g)
   call emit_15var_o1(u, g)
   call emit_star_o1(u, g)
   call emit_2var_o2(u, g)
   call emit_2var_o3(u, g)
   close(u)
contains

   subroutine emit_support(u, g)
      use auto_diff_r2_common
      use support_functions, only: sgn, Heaviside, int_real_pow, int_int_pow, log_int, &
         max_real_int, max_int_real, min_int_real, min_real_int
      implicit none
      integer, intent(in) :: u
      type(grid_data), intent(in) :: g
      integer :: i, j, ix_pows(10), iy_pows(10)
      character(len=1) :: tab
      tab = achar(9)
      ix_pows = [ -huge(0) - 1, -100000, -3, -2, -1, 0, 1, 2, 7, 50000 ]
      iy_pows = [ -huge(0) - 1, -4, -3, -2, -1, 0, 1, 2, 3, 31 ]
      do i = 1, N_RGRID
         write(u, '(A,I0,A,A)') 'SUP'//tab//'sgn'//tab, i - 1, tab//'-'//tab, hex64(sgn(g%rgrid(i)))
         write(u, '(A,I0,A,A)') 'SUP'//tab//'Heaviside'//tab, i - 1, tab//'-'//tab, hex64(Heaviside(g%rgrid(i)))
      end do
      do i = 1, N_IGRID
         write(u, '(A,I0,A,A)') 'SUP'//tab//'log_int'//tab, g%igrid(i), tab//'-'//tab, hex64(log_int(g%igrid(i)))
      end do
      do i = 1, N_IGRID
         do j = 1, N_RGRID
            write(u, '(A,I0,A,I0,A,A)') 'SUP'//tab//'int_real_pow'//tab, g%igrid(i), tab, j - 1, tab, hex64(int_real_pow(g%igrid(i), g%rgrid(j)))
            write(u, '(A,I0,A,I0,A,A)') 'SUP'//tab//'max_int_real'//tab, g%igrid(i), tab, j - 1, tab, hex64(max_int_real(g%igrid(i), g%rgrid(j)))
            write(u, '(A,I0,A,I0,A,A)') 'SUP'//tab//'min_int_real'//tab, g%igrid(i), tab, j - 1, tab, hex64(min_int_real(g%igrid(i), g%rgrid(j)))
         end do
      end do
      do i = 1, N_RGRID
         do j = 1, N_IGRID
            write(u, '(A,I0,A,I0,A,A)') 'SUP'//tab//'max_real_int'//tab, i - 1, tab, g%igrid(j), tab, hex64(max_real_int(g%rgrid(i), g%igrid(j)))
            write(u, '(A,I0,A,I0,A,A)') 'SUP'//tab//'min_real_int'//tab, i - 1, tab, g%igrid(j), tab, hex64(min_real_int(g%rgrid(i), g%igrid(j)))
         end do
      end do
      do i = 1, 10
         do j = 1, 10
            if (ix_pows(i) == 0 .and. iy_pows(j) < 0) cycle
            write(u, '(A,I0,A,I0,A,A)') 'SUP'//tab//'int_int_pow'//tab, ix_pows(i), tab, iy_pows(j), tab, hex64(int_int_pow(ix_pows(i), iy_pows(j)))
         end do
      end do
   end subroutine emit_support

   subroutine emit_1var_o1(u, g)
      use auto_diff_r2_common
      use auto_diff_real_1var_order1_module
      implicit none
      integer, intent(in) :: u
      type(grid_data), intent(in) :: g
      type(auto_diff_real_1var_order1) :: xs(N_SEEDS), res
      integer :: ix, iy, ip, k, lane
      integer, parameter :: assign_ix(5) = [1, 2, 14, 16, 17]
      character(len=289) :: mbuf
      real(dp) :: vec(2)
      character(len=1) :: tab
      tab = achar(9)

      do ix = 1, N_SEEDS
      xs(ix)%val = g%seed_val(ix)
      call seed_d1(ix, 1, xs(ix)%d1val1)
         vec(1:2) = [ xs(ix)%val, xs(ix)%d1val1 ]
         call write_seed_vec(u, '1var_o1', ix - 1, vec)
      end do

      do ix = 1, N_SEEDS
         res = -xs(ix)
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'unary_minus', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = abs(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'abs', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sqrt(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'sqrt', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = exp(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'exp', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'log', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_log(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'safe_log', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log10(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'log10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_log10(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'safe_log10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sin(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'sin', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = cos(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'cos', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tan(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'tan', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sinh(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'sinh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = cosh(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'cosh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tanh(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'tanh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asin(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'asin', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = acos(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'acos', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atan(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'atan', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asinh(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'asinh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         if (ix == 17) cycle
         res = acosh(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'acosh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atanh(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'atanh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow2(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'pow2', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow3(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'pow3', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow4(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'pow4', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow5(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'pow5', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow6(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'pow6', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow7(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'pow7', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sign(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'sign', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_sqrt(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'safe_sqrt', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = expm1(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'expm1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = exp10(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'exp10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = powm1(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'powm1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log1p(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'log1p', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log2(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'log2', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sinpi(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'sinpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         if (ix == 14 .or. ix == 15) cycle
         res = cospi(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'cospi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tanpi(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'tanpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asinpi(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'asinpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = acospi(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'acospi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atanpi(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'atanpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow8(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'pow8', ix - 1, vec)
      end do
      do ip = 1, N_MUPARAM
         ix = mod(2 * ip - 1, N_SEEDS) + 1
         res = make_unop(xs(ix), g%mu_val(ip), g%mu_d1x(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'make_unop', ix - 1, ip - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = differentiate_1(xs(ix))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'differentiate_1', ix - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) + xs(g%bin_sy(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'add', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) - xs(g%bin_sy(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'sub', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) * xs(g%bin_sy(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'mul', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) / xs(g%bin_sy(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'div', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = pow(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'pow', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = max(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'max', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = min(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'min', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = dim(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'dim', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_MBPARAM
         ix = g%bin_sx(ip); iy = g%bin_sy(ip)
         res = make_binop(xs(ix), xs(iy), g%mb_val(ip), g%mb_d1x(ip), g%mb_d1y(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'make_binop', ip - 1, ip - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) + g%rgrid(g%re_ir(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'add_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) + xs(g%re_sx(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'add_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) - g%rgrid(g%re_ir(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'sub_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) - xs(g%re_sx(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'sub_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) * g%rgrid(g%re_ir(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'mul_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) * xs(g%re_sx(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'mul_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) / g%rgrid(g%re_ir(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'div_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) / xs(g%re_sx(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'div_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = pow(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'pow_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = pow(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'pow_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = max(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'max_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = max(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'max_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = min(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'min_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = min(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'min_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = dim(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'dim_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = dim(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'dim_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) + g%igrid(g%in_ii(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'add_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) + xs(g%in_sx(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'add_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) - g%igrid(g%in_ii(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'sub_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) - xs(g%in_sx(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'sub_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) * g%igrid(g%in_ii(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'mul_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) * xs(g%in_sx(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'mul_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) / g%igrid(g%in_ii(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'div_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) / xs(g%in_sx(ip))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'div_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = pow(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'pow_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = pow(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'pow_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = max(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'max_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = max(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'max_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = min(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'min_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = min(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'min_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = dim(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'dim_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = dim(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op2_vec(u, '1var_o1', 'dim_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, 5
         ix = assign_ix(ip)
         res = xs(17)
         res = xs(ix)
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'assign_from_self', ix - 1, vec)
      end do
      do ip = 1, N_RGRID
         res = xs(17)
         res = g%rgrid(ip)
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'assign_from_real_dp', ip - 1, vec)
      end do
      do ip = 1, N_IGRID
         res = xs(17)
         res = g%igrid(ip)
         vec(1:2) = [ res%val, res%d1val1 ]
         call write_op1_vec(u, '1var_o1', 'assign_from_int', ip - 1, vec)
      end do
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) == xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'equal_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) == g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'equal_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) == xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'equal_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) == g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'equal_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) == xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'equal_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) /= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'neq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) /= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'neq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) /= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'neq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) /= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'neq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) /= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'neq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) > xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'greater_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) > g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'greater_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) > xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'greater_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) > g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'greater_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) > xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'greater_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) < xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'less_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) < g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'less_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) < xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'less_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) < g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'less_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) < xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'less_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) <= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'leq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) <= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'leq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) <= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'leq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) <= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'leq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) <= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'leq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) >= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'geq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) >= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'geq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) >= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'geq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) >= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'geq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) >= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'1var_o1'//tab//'geq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
   end subroutine emit_1var_o1

   subroutine emit_2var_o1(u, g)
      use auto_diff_r2_common
      use auto_diff_real_2var_order1_module
      implicit none
      integer, intent(in) :: u
      type(grid_data), intent(in) :: g
      type(auto_diff_real_2var_order1) :: xs(N_SEEDS), res
      integer :: ix, iy, ip, k, lane
      integer, parameter :: assign_ix(5) = [1, 2, 14, 16, 17]
      character(len=289) :: mbuf
      real(dp) :: vec(3)
      character(len=1) :: tab
      tab = achar(9)

      do ix = 1, N_SEEDS
      xs(ix)%val = g%seed_val(ix)
      call seed_d1(ix, 1, xs(ix)%d1val1)
      call seed_d1(ix, 2, xs(ix)%d1val2)
         vec(1:3) = [ xs(ix)%val, xs(ix)%d1val1, xs(ix)%d1val2 ]
         call write_seed_vec(u, '2var_o1', ix - 1, vec)
      end do

      do ix = 1, N_SEEDS
         res = -xs(ix)
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'unary_minus', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = abs(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'abs', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sqrt(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'sqrt', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = exp(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'exp', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'log', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_log(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'safe_log', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log10(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'log10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_log10(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'safe_log10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sin(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'sin', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = cos(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'cos', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tan(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'tan', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sinh(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'sinh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = cosh(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'cosh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tanh(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'tanh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asin(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'asin', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = acos(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'acos', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atan(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'atan', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asinh(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'asinh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         if (ix == 17) cycle
         res = acosh(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'acosh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atanh(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'atanh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow2(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'pow2', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow3(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'pow3', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow4(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'pow4', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow5(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'pow5', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow6(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'pow6', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow7(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'pow7', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sign(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'sign', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_sqrt(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'safe_sqrt', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = expm1(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'expm1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = exp10(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'exp10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = powm1(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'powm1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log1p(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'log1p', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log2(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'log2', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sinpi(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'sinpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         if (ix == 14 .or. ix == 15) cycle
         res = cospi(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'cospi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tanpi(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'tanpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asinpi(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'asinpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = acospi(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'acospi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atanpi(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'atanpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow8(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'pow8', ix - 1, vec)
      end do
      do ip = 1, N_MUPARAM
         ix = mod(2 * ip - 1, N_SEEDS) + 1
         res = make_unop(xs(ix), g%mu_val(ip), g%mu_d1x(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'make_unop', ix - 1, ip - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = differentiate_1(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'differentiate_1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = differentiate_2(xs(ix))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'differentiate_2', ix - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) + xs(g%bin_sy(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'add', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) - xs(g%bin_sy(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'sub', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) * xs(g%bin_sy(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'mul', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) / xs(g%bin_sy(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'div', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = pow(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'pow', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = max(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'max', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = min(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'min', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = dim(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'dim', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_MBPARAM
         ix = g%bin_sx(ip); iy = g%bin_sy(ip)
         res = make_binop(xs(ix), xs(iy), g%mb_val(ip), g%mb_d1x(ip), g%mb_d1y(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'make_binop', ip - 1, ip - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) + g%rgrid(g%re_ir(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'add_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) + xs(g%re_sx(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'add_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) - g%rgrid(g%re_ir(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'sub_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) - xs(g%re_sx(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'sub_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) * g%rgrid(g%re_ir(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'mul_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) * xs(g%re_sx(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'mul_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) / g%rgrid(g%re_ir(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'div_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) / xs(g%re_sx(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'div_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = pow(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'pow_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = pow(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'pow_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = max(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'max_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = max(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'max_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = min(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'min_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = min(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'min_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = dim(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'dim_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = dim(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'dim_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) + g%igrid(g%in_ii(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'add_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) + xs(g%in_sx(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'add_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) - g%igrid(g%in_ii(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'sub_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) - xs(g%in_sx(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'sub_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) * g%igrid(g%in_ii(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'mul_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) * xs(g%in_sx(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'mul_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) / g%igrid(g%in_ii(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'div_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) / xs(g%in_sx(ip))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'div_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = pow(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'pow_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = pow(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'pow_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = max(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'max_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = max(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'max_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = min(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'min_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = min(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'min_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = dim(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'dim_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = dim(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op2_vec(u, '2var_o1', 'dim_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, 5
         ix = assign_ix(ip)
         res = xs(17)
         res = xs(ix)
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'assign_from_self', ix - 1, vec)
      end do
      do ip = 1, N_RGRID
         res = xs(17)
         res = g%rgrid(ip)
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'assign_from_real_dp', ip - 1, vec)
      end do
      do ip = 1, N_IGRID
         res = xs(17)
         res = g%igrid(ip)
         vec(1:3) = [ res%val, res%d1val1, res%d1val2 ]
         call write_op1_vec(u, '2var_o1', 'assign_from_int', ip - 1, vec)
      end do
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) == xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'equal_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) == g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'equal_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) == xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'equal_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) == g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'equal_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) == xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'equal_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) /= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'neq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) /= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'neq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) /= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'neq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) /= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'neq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) /= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'neq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) > xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'greater_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) > g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'greater_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) > xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'greater_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) > g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'greater_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) > xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'greater_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) < xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'less_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) < g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'less_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) < xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'less_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) < g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'less_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) < xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'less_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) <= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'leq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) <= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'leq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) <= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'leq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) <= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'leq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) <= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'leq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) >= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'geq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) >= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'geq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) >= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'geq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) >= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'geq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) >= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o1'//tab//'geq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
   end subroutine emit_2var_o1

   subroutine emit_4var_o1(u, g)
      use auto_diff_r2_common
      use auto_diff_real_4var_order1_module
      implicit none
      integer, intent(in) :: u
      type(grid_data), intent(in) :: g
      type(auto_diff_real_4var_order1) :: xs(N_SEEDS), res
      integer :: ix, iy, ip, k, lane
      integer, parameter :: assign_ix(5) = [1, 2, 14, 16, 17]
      character(len=289) :: mbuf
      real(dp) :: vec(5)
      character(len=1) :: tab
      tab = achar(9)

      do ix = 1, N_SEEDS
      xs(ix)%val = g%seed_val(ix)
      call seed_d1(ix, 1, xs(ix)%d1val1)
      call seed_d1(ix, 2, xs(ix)%d1val2)
      call seed_d1(ix, 3, xs(ix)%d1val3)
      call seed_d1(ix, 4, xs(ix)%d1val4)
         vec(1:5) = [ xs(ix)%val, xs(ix)%d1val1, xs(ix)%d1val2, xs(ix)%d1val3, xs(ix)%d1val4 ]
         call write_seed_vec(u, '4var_o1', ix - 1, vec)
      end do

      do ix = 1, N_SEEDS
         res = -xs(ix)
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'unary_minus', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = abs(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'abs', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sqrt(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'sqrt', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = exp(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'exp', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'log', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_log(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'safe_log', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log10(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'log10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_log10(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'safe_log10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sin(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'sin', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = cos(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'cos', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tan(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'tan', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sinh(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'sinh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = cosh(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'cosh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tanh(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'tanh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asin(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'asin', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = acos(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'acos', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atan(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'atan', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asinh(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'asinh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         if (ix == 17) cycle
         res = acosh(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'acosh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atanh(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'atanh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow2(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'pow2', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow3(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'pow3', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow4(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'pow4', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow5(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'pow5', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow6(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'pow6', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow7(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'pow7', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sign(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'sign', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_sqrt(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'safe_sqrt', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = expm1(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'expm1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = exp10(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'exp10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = powm1(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'powm1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log1p(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'log1p', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log2(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'log2', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sinpi(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'sinpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         if (ix == 14 .or. ix == 15) cycle
         res = cospi(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'cospi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tanpi(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'tanpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asinpi(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'asinpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = acospi(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'acospi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atanpi(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'atanpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow8(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'pow8', ix - 1, vec)
      end do
      do ip = 1, N_MUPARAM
         ix = mod(2 * ip - 1, N_SEEDS) + 1
         res = make_unop(xs(ix), g%mu_val(ip), g%mu_d1x(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'make_unop', ix - 1, ip - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = differentiate_1(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'differentiate_1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = differentiate_2(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'differentiate_2', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = differentiate_3(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'differentiate_3', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = differentiate_4(xs(ix))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'differentiate_4', ix - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) + xs(g%bin_sy(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'add', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) - xs(g%bin_sy(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'sub', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) * xs(g%bin_sy(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'mul', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) / xs(g%bin_sy(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'div', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = pow(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'pow', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = max(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'max', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = min(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'min', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = dim(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'dim', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_MBPARAM
         ix = g%bin_sx(ip); iy = g%bin_sy(ip)
         res = make_binop(xs(ix), xs(iy), g%mb_val(ip), g%mb_d1x(ip), g%mb_d1y(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'make_binop', ip - 1, ip - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) + g%rgrid(g%re_ir(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'add_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) + xs(g%re_sx(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'add_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) - g%rgrid(g%re_ir(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'sub_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) - xs(g%re_sx(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'sub_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) * g%rgrid(g%re_ir(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'mul_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) * xs(g%re_sx(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'mul_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) / g%rgrid(g%re_ir(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'div_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) / xs(g%re_sx(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'div_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = pow(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'pow_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = pow(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'pow_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = max(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'max_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = max(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'max_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = min(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'min_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = min(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'min_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = dim(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'dim_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = dim(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'dim_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) + g%igrid(g%in_ii(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'add_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) + xs(g%in_sx(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'add_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) - g%igrid(g%in_ii(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'sub_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) - xs(g%in_sx(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'sub_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) * g%igrid(g%in_ii(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'mul_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) * xs(g%in_sx(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'mul_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) / g%igrid(g%in_ii(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'div_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) / xs(g%in_sx(ip))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'div_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = pow(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'pow_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = pow(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'pow_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = max(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'max_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = max(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'max_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = min(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'min_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = min(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'min_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = dim(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'dim_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = dim(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op2_vec(u, '4var_o1', 'dim_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, 5
         ix = assign_ix(ip)
         res = xs(17)
         res = xs(ix)
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'assign_from_self', ix - 1, vec)
      end do
      do ip = 1, N_RGRID
         res = xs(17)
         res = g%rgrid(ip)
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'assign_from_real_dp', ip - 1, vec)
      end do
      do ip = 1, N_IGRID
         res = xs(17)
         res = g%igrid(ip)
         vec(1:5) = [ res%val, res%d1val1, res%d1val2, res%d1val3, res%d1val4 ]
         call write_op1_vec(u, '4var_o1', 'assign_from_int', ip - 1, vec)
      end do
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) == xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'equal_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) == g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'equal_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) == xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'equal_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) == g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'equal_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) == xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'equal_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) /= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'neq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) /= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'neq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) /= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'neq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) /= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'neq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) /= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'neq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) > xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'greater_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) > g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'greater_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) > xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'greater_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) > g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'greater_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) > xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'greater_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) < xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'less_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) < g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'less_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) < xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'less_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) < g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'less_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) < xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'less_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) <= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'leq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) <= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'leq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) <= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'leq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) <= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'leq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) <= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'leq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) >= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'geq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) >= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'geq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) >= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'geq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) >= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'geq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) >= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'4var_o1'//tab//'geq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
   end subroutine emit_4var_o1

   subroutine emit_15var_o1(u, g)
      use auto_diff_r2_common
      use auto_diff_real_15var_order1_module
      implicit none
      integer, intent(in) :: u
      type(grid_data), intent(in) :: g
      type(auto_diff_real_15var_order1) :: xs(N_SEEDS), res
      integer :: ix, iy, ip, k, lane
      integer, parameter :: assign_ix(5) = [1, 2, 14, 16, 17]
      character(len=289) :: mbuf
      real(dp) :: vec(16)
      character(len=1) :: tab
      tab = achar(9)

      do ix = 1, N_SEEDS
      xs(ix)%val = g%seed_val(ix)
      do lane = 1, 15
         call seed_d1(ix, lane, xs(ix)%d1Array(lane))
      end do
         vec(1) = xs(ix)%val; vec(2:16) = xs(ix)%d1Array(1:15)
         call write_seed_vec(u, '15var_o1', ix - 1, vec)
      end do

      do ix = 1, N_SEEDS
         res = -xs(ix)
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'unary_minus', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = abs(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'abs', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sqrt(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'sqrt', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = exp(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'exp', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'log', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_log(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'safe_log', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log10(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'log10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_log10(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'safe_log10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sin(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'sin', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = cos(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'cos', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tan(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'tan', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sinh(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'sinh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = cosh(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'cosh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tanh(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'tanh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asin(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'asin', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = acos(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'acos', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atan(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'atan', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asinh(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'asinh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         if (ix == 17) cycle
         res = acosh(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'acosh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atanh(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'atanh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow2(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'pow2', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow3(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'pow3', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow4(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'pow4', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow5(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'pow5', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow6(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'pow6', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow7(xs(ix))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'pow7', ix - 1, vec)
      end do
      do ip = 1, N_MUPARAM
         ix = mod(2 * ip - 1, N_SEEDS) + 1
         res = make_unop(xs(ix), g%mu_val(ip), g%mu_d1x(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'make_unop', ix - 1, ip - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) + xs(g%bin_sy(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'add', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) - xs(g%bin_sy(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'sub', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) * xs(g%bin_sy(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'mul', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) / xs(g%bin_sy(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'div', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = pow(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'pow', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = max(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'max', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = min(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'min', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = dim(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'dim', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_MBPARAM
         ix = g%bin_sx(ip); iy = g%bin_sy(ip)
         res = make_binop(xs(ix), xs(iy), g%mb_val(ip), g%mb_d1x(ip), g%mb_d1y(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'make_binop', ip - 1, ip - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) + g%rgrid(g%re_ir(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'add_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) + xs(g%re_sx(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'add_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) - g%rgrid(g%re_ir(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'sub_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) - xs(g%re_sx(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'sub_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) * g%rgrid(g%re_ir(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'mul_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) * xs(g%re_sx(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'mul_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) / g%rgrid(g%re_ir(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'div_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) / xs(g%re_sx(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'div_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = pow(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'pow_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = pow(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'pow_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = max(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'max_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = max(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'max_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = min(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'min_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = min(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'min_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = dim(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'dim_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = dim(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'dim_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) + g%igrid(g%in_ii(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'add_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) + xs(g%in_sx(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'add_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) - g%igrid(g%in_ii(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'sub_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) - xs(g%in_sx(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'sub_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) * g%igrid(g%in_ii(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'mul_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) * xs(g%in_sx(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'mul_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) / g%igrid(g%in_ii(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'div_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) / xs(g%in_sx(ip))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'div_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = pow(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'pow_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = pow(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'pow_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = max(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'max_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = max(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'max_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = min(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'min_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = min(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'min_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = dim(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'dim_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = dim(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op2_vec(u, '15var_o1', 'dim_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, 5
         ix = assign_ix(ip)
         res = xs(17)
         res = xs(ix)
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'assign_from_self', ix - 1, vec)
      end do
      do ip = 1, N_RGRID
         res = xs(17)
         res = g%rgrid(ip)
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'assign_from_real_dp', ip - 1, vec)
      end do
      do ip = 1, N_IGRID
         res = xs(17)
         res = g%igrid(ip)
         vec(1) = res%val; vec(2:16) = res%d1Array(1:15)
         call write_op1_vec(u, '15var_o1', 'assign_from_int', ip - 1, vec)
      end do
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) == xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'equal_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) == g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'equal_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) == xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'equal_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) == g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'equal_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) == xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'equal_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) /= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'neq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) /= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'neq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) /= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'neq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) /= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'neq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) /= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'neq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) > xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'greater_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) > g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'greater_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) > xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'greater_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) > g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'greater_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) > xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'greater_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) < xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'less_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) < g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'less_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) < xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'less_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) < g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'less_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) < xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'less_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) <= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'leq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) <= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'leq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) <= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'leq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) <= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'leq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) <= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'leq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) >= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'geq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) >= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'geq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) >= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'geq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) >= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'geq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) >= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'15var_o1'//tab//'geq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
   end subroutine emit_15var_o1

   subroutine emit_star_o1(u, g)
      use auto_diff_r2_common
      use auto_diff_real_star_order1_module
      implicit none
      integer, intent(in) :: u
      type(grid_data), intent(in) :: g
      type(auto_diff_real_star_order1) :: xs(N_SEEDS), res
      integer :: ix, iy, ip, k, lane
      integer, parameter :: assign_ix(5) = [1, 2, 14, 16, 17]
      character(len=289) :: mbuf
      real(dp) :: vec(34)
      character(len=1) :: tab
      tab = achar(9)

      do ix = 1, N_SEEDS
      xs(ix)%val = g%seed_val(ix)
      do lane = 1, 33
         call seed_d1(ix, lane, xs(ix)%d1Array(lane))
      end do
         vec(1) = xs(ix)%val; vec(2:34) = xs(ix)%d1Array(1:33)
         call write_seed_vec(u, 'star_o1', ix - 1, vec)
      end do

      do ix = 1, N_SEEDS
         res = -xs(ix)
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'unary_minus', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = abs(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'abs', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sqrt(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'sqrt', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = exp(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'exp', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'log', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_log(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'safe_log', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log10(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'log10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_log10(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'safe_log10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sin(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'sin', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = cos(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'cos', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tan(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'tan', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sinh(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'sinh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = cosh(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'cosh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tanh(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'tanh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asin(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'asin', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = acos(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'acos', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atan(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'atan', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asinh(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'asinh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         if (ix == 17) cycle
         res = acosh(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'acosh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atanh(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'atanh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow2(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'pow2', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow3(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'pow3', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow4(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'pow4', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow5(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'pow5', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow6(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'pow6', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow7(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'pow7', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sign(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'sign', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_sqrt(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'safe_sqrt', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = expm1(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'expm1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = exp10(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'exp10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = powm1(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'powm1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log1p(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'log1p', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log2(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'log2', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sinpi(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'sinpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         if (ix == 14 .or. ix == 15) cycle
         res = cospi(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'cospi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tanpi(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'tanpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asinpi(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'asinpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = acospi(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'acospi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atanpi(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'atanpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow8(xs(ix))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'pow8', ix - 1, vec)
      end do
      do ip = 1, N_MUPARAM
         ix = mod(2 * ip - 1, N_SEEDS) + 1
         res = make_unop(xs(ix), g%mu_val(ip), g%mu_d1x(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'make_unop', ix - 1, ip - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) + xs(g%bin_sy(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'add', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) - xs(g%bin_sy(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'sub', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) * xs(g%bin_sy(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'mul', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) / xs(g%bin_sy(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'div', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = pow(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'pow', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = max(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'max', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = min(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'min', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = dim(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'dim', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_MBPARAM
         ix = g%bin_sx(ip); iy = g%bin_sy(ip)
         res = make_binop(xs(ix), xs(iy), g%mb_val(ip), g%mb_d1x(ip), g%mb_d1y(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'make_binop', ip - 1, ip - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) + g%rgrid(g%re_ir(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'add_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) + xs(g%re_sx(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'add_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) - g%rgrid(g%re_ir(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'sub_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) - xs(g%re_sx(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'sub_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) * g%rgrid(g%re_ir(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'mul_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) * xs(g%re_sx(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'mul_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) / g%rgrid(g%re_ir(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'div_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) / xs(g%re_sx(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'div_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = pow(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'pow_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = pow(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'pow_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = max(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'max_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = max(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'max_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = min(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'min_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = min(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'min_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = dim(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'dim_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = dim(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'dim_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) + g%igrid(g%in_ii(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'add_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) + xs(g%in_sx(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'add_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) - g%igrid(g%in_ii(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'sub_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) - xs(g%in_sx(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'sub_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) * g%igrid(g%in_ii(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'mul_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) * xs(g%in_sx(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'mul_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) / g%igrid(g%in_ii(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'div_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) / xs(g%in_sx(ip))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'div_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = pow(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'pow_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = pow(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'pow_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = max(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'max_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = max(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'max_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = min(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'min_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = min(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'min_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = dim(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'dim_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = dim(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op2_vec(u, 'star_o1', 'dim_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, 5
         ix = assign_ix(ip)
         res = xs(17)
         res = xs(ix)
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'assign_from_self', ix - 1, vec)
      end do
      do ip = 1, N_RGRID
         res = xs(17)
         res = g%rgrid(ip)
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'assign_from_real_dp', ip - 1, vec)
      end do
      do ip = 1, N_IGRID
         res = xs(17)
         res = g%igrid(ip)
         vec(1) = res%val; vec(2:34) = res%d1Array(1:33)
         call write_op1_vec(u, 'star_o1', 'assign_from_int', ip - 1, vec)
      end do
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) == xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'equal_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) == g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'equal_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) == xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'equal_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) == g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'equal_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) == xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'equal_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) /= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'neq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) /= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'neq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) /= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'neq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) /= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'neq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) /= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'neq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) > xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'greater_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) > g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'greater_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) > xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'greater_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) > g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'greater_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) > xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'greater_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) < xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'less_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) < g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'less_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) < xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'less_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) < g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'less_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) < xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'less_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) <= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'leq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) <= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'leq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) <= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'leq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) <= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'leq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) <= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'leq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) >= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'geq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) >= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'geq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) >= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'geq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) >= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'geq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) >= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'star_o1'//tab//'geq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
   end subroutine emit_star_o1

   subroutine emit_2var_o2(u, g)
      use auto_diff_r2_common
      use auto_diff_real_2var_order2_module
      implicit none
      integer, intent(in) :: u
      type(grid_data), intent(in) :: g
      type(auto_diff_real_2var_order2) :: xs(N_SEEDS), res
      integer :: ix, iy, ip, k, lane
      integer, parameter :: assign_ix(5) = [1, 2, 14, 16, 17]
      character(len=289) :: mbuf
      real(dp) :: vec(6)
      character(len=1) :: tab
      tab = achar(9)

      do ix = 1, N_SEEDS
      xs(ix)%val = g%seed_val(ix)
      call seed_d1(ix, 1, xs(ix)%d1val1)
      call seed_d1(ix, 2, xs(ix)%d1val2)
      xs(ix)%d2val1 = seed_ho(ix, 1)
      xs(ix)%d1val1_d1val2 = seed_ho(ix, 2)
      xs(ix)%d2val2 = seed_ho(ix, 3)
         vec(1:6) = [ xs(ix)%val, xs(ix)%d1val1, xs(ix)%d1val2, xs(ix)%d2val1, xs(ix)%d1val1_d1val2, xs(ix)%d2val2 ]
         call write_seed_vec(u, '2var_o2', ix - 1, vec)
      end do

      do ix = 1, N_SEEDS
         res = -xs(ix)
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'unary_minus', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = abs(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'abs', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sqrt(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'sqrt', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = exp(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'exp', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'log', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_log(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'safe_log', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log10(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'log10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_log10(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'safe_log10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sin(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'sin', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = cos(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'cos', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tan(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'tan', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sinh(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'sinh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = cosh(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'cosh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tanh(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'tanh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asin(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'asin', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = acos(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'acos', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atan(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'atan', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asinh(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'asinh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         if (ix == 17) cycle
         res = acosh(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'acosh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atanh(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'atanh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow2(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'pow2', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow3(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'pow3', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow4(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'pow4', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow5(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'pow5', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow6(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'pow6', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow7(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'pow7', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sign(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'sign', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_sqrt(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'safe_sqrt', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = expm1(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'expm1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = exp10(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'exp10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = powm1(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'powm1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log1p(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'log1p', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log2(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'log2', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sinpi(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'sinpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         if (ix == 14 .or. ix == 15) cycle
         res = cospi(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'cospi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tanpi(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'tanpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asinpi(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'asinpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = acospi(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'acospi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atanpi(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'atanpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow8(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'pow8', ix - 1, vec)
      end do
      do ip = 1, N_MUPARAM
         ix = mod(2 * ip - 1, N_SEEDS) + 1
         res = make_unop(xs(ix), g%mu_val(ip), g%mu_d1x(ip), g%mu_d2x(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'make_unop', ix - 1, ip - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = differentiate_1(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'differentiate_1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = differentiate_2(xs(ix))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'differentiate_2', ix - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) + xs(g%bin_sy(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'add', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) - xs(g%bin_sy(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'sub', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) * xs(g%bin_sy(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'mul', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) / xs(g%bin_sy(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'div', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = pow(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'pow', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = max(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'max', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = min(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'min', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = dim(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'dim', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_MBPARAM
         ix = g%bin_sx(ip); iy = g%bin_sy(ip)
         res = make_binop(xs(ix), xs(iy), g%mb_val(ip), g%mb_d1x(ip), g%mb_d1y(ip), g%mb_d2x(ip), g%mb_d1xy(ip), g%mb_d2y(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'make_binop', ip - 1, ip - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) + g%rgrid(g%re_ir(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'add_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) + xs(g%re_sx(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'add_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) - g%rgrid(g%re_ir(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'sub_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) - xs(g%re_sx(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'sub_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) * g%rgrid(g%re_ir(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'mul_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) * xs(g%re_sx(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'mul_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) / g%rgrid(g%re_ir(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'div_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) / xs(g%re_sx(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'div_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = pow(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'pow_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = pow(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'pow_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = max(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'max_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = max(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'max_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = min(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'min_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = min(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'min_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = dim(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'dim_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = dim(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'dim_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) + g%igrid(g%in_ii(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'add_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) + xs(g%in_sx(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'add_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) - g%igrid(g%in_ii(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'sub_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) - xs(g%in_sx(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'sub_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) * g%igrid(g%in_ii(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'mul_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) * xs(g%in_sx(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'mul_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) / g%igrid(g%in_ii(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'div_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) / xs(g%in_sx(ip))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'div_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = pow(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'pow_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = pow(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'pow_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = max(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'max_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = max(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'max_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = min(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'min_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = min(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'min_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = dim(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'dim_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = dim(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op2_vec(u, '2var_o2', 'dim_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, 5
         ix = assign_ix(ip)
         res = xs(17)
         res = xs(ix)
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'assign_from_self', ix - 1, vec)
      end do
      do ip = 1, N_RGRID
         res = xs(17)
         res = g%rgrid(ip)
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'assign_from_real_dp', ip - 1, vec)
      end do
      do ip = 1, N_IGRID
         res = xs(17)
         res = g%igrid(ip)
         vec(1:6) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2 ]
         call write_op1_vec(u, '2var_o2', 'assign_from_int', ip - 1, vec)
      end do
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) == xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'equal_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) == g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'equal_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) == xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'equal_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) == g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'equal_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) == xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'equal_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) /= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'neq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) /= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'neq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) /= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'neq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) /= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'neq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) /= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'neq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) > xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'greater_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) > g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'greater_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) > xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'greater_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) > g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'greater_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) > xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'greater_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) < xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'less_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) < g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'less_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) < xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'less_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) < g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'less_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) < xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'less_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) <= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'leq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) <= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'leq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) <= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'leq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) <= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'leq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) <= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'leq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) >= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'geq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) >= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'geq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) >= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'geq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) >= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'geq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) >= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o2'//tab//'geq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
   end subroutine emit_2var_o2

   subroutine emit_2var_o3(u, g)
      use auto_diff_r2_common
      use auto_diff_real_2var_order3_module
      implicit none
      integer, intent(in) :: u
      type(grid_data), intent(in) :: g
      type(auto_diff_real_2var_order3) :: xs(N_SEEDS), res
      integer :: ix, iy, ip, k, lane
      integer, parameter :: assign_ix(5) = [1, 2, 14, 16, 17]
      character(len=289) :: mbuf
      real(dp) :: vec(10)
      character(len=1) :: tab
      tab = achar(9)

      do ix = 1, N_SEEDS
      xs(ix)%val = g%seed_val(ix)
      call seed_d1(ix, 1, xs(ix)%d1val1)
      call seed_d1(ix, 2, xs(ix)%d1val2)
      xs(ix)%d2val1 = seed_ho(ix, 1)
      xs(ix)%d1val1_d1val2 = seed_ho(ix, 2)
      xs(ix)%d2val2 = seed_ho(ix, 3)
      xs(ix)%d3val1 = seed_ho(ix, 4)
      xs(ix)%d2val1_d1val2 = seed_ho(ix, 5)
      xs(ix)%d1val1_d2val2 = seed_ho(ix, 6)
      xs(ix)%d3val2 = seed_ho(ix, 7)
         vec(1:10) = [ xs(ix)%val, xs(ix)%d1val1, xs(ix)%d1val2, xs(ix)%d2val1, xs(ix)%d1val1_d1val2, xs(ix)%d2val2, &
         xs(ix)%d3val1, xs(ix)%d2val1_d1val2, xs(ix)%d1val1_d2val2, xs(ix)%d3val2 ]
         call write_seed_vec(u, '2var_o3', ix - 1, vec)
      end do

      do ix = 1, N_SEEDS
         res = -xs(ix)
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'unary_minus', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = abs(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'abs', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sqrt(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'sqrt', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = exp(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'exp', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'log', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_log(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'safe_log', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log10(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'log10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_log10(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'safe_log10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sin(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'sin', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = cos(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'cos', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tan(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'tan', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sinh(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'sinh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = cosh(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'cosh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tanh(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'tanh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asin(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'asin', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = acos(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'acos', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atan(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'atan', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asinh(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'asinh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         if (ix == 17) cycle
         res = acosh(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'acosh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atanh(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'atanh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow2(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'pow2', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow3(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'pow3', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow4(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'pow4', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow5(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'pow5', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow6(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'pow6', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow7(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'pow7', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sign(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'sign', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_sqrt(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'safe_sqrt', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = expm1(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'expm1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = exp10(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'exp10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = powm1(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'powm1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log1p(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'log1p', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log2(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'log2', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sinpi(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'sinpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         if (ix == 14 .or. ix == 15) cycle
         res = cospi(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'cospi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tanpi(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'tanpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asinpi(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'asinpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = acospi(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'acospi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atanpi(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'atanpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow8(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'pow8', ix - 1, vec)
      end do
      do ip = 1, N_MUPARAM
         ix = mod(2 * ip - 1, N_SEEDS) + 1
         res = make_unop(xs(ix), g%mu_val(ip), g%mu_d1x(ip), g%mu_d2x(ip), g%mu_d3x(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'make_unop', ix - 1, ip - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = differentiate_1(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'differentiate_1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = differentiate_2(xs(ix))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'differentiate_2', ix - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) + xs(g%bin_sy(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'add', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) - xs(g%bin_sy(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'sub', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) * xs(g%bin_sy(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'mul', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) / xs(g%bin_sy(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'div', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = pow(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'pow', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = max(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'max', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = min(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'min', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = dim(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'dim', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_MBPARAM
         ix = g%bin_sx(ip); iy = g%bin_sy(ip)
         res = make_binop(xs(ix), xs(iy), g%mb_val(ip), g%mb_d1x(ip), g%mb_d1y(ip), g%mb_d2x(ip), g%mb_d1xy(ip), g%mb_d2y(ip), &
            g%mb_d3x(ip), g%mb_d2xy(ip), g%mb_d1xy2(ip), g%mb_d3y(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'make_binop', ip - 1, ip - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) + g%rgrid(g%re_ir(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'add_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) + xs(g%re_sx(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'add_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) - g%rgrid(g%re_ir(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'sub_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) - xs(g%re_sx(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'sub_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) * g%rgrid(g%re_ir(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'mul_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) * xs(g%re_sx(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'mul_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) / g%rgrid(g%re_ir(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'div_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) / xs(g%re_sx(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'div_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = pow(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'pow_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = pow(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'pow_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = max(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'max_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = max(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'max_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = min(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'min_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = min(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'min_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = dim(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'dim_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = dim(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'dim_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) + g%igrid(g%in_ii(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'add_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) + xs(g%in_sx(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'add_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) - g%igrid(g%in_ii(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'sub_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) - xs(g%in_sx(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'sub_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) * g%igrid(g%in_ii(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'mul_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) * xs(g%in_sx(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'mul_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) / g%igrid(g%in_ii(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'div_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) / xs(g%in_sx(ip))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'div_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = pow(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'pow_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = pow(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'pow_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = max(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'max_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = max(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'max_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = min(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'min_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = min(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'min_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = dim(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'dim_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = dim(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op2_vec(u, '2var_o3', 'dim_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, 5
         ix = assign_ix(ip)
         res = xs(17)
         res = xs(ix)
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'assign_from_self', ix - 1, vec)
      end do
      do ip = 1, N_RGRID
         res = xs(17)
         res = g%rgrid(ip)
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'assign_from_real_dp', ip - 1, vec)
      end do
      do ip = 1, N_IGRID
         res = xs(17)
         res = g%igrid(ip)
         vec(1:10) = [ res%val, res%d1val1, res%d1val2, res%d2val1, res%d1val1_d1val2, res%d2val2, &
         res%d3val1, res%d2val1_d1val2, res%d1val1_d2val2, res%d3val2 ]
         call write_op1_vec(u, '2var_o3', 'assign_from_int', ip - 1, vec)
      end do
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) == xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'equal_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) == g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'equal_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) == xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'equal_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) == g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'equal_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) == xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'equal_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) /= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'neq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) /= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'neq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) /= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'neq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) /= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'neq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) /= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'neq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) > xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'greater_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) > g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'greater_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) > xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'greater_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) > g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'greater_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) > xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'greater_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) < xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'less_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) < g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'less_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) < xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'less_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) < g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'less_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) < xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'less_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) <= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'leq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) <= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'leq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) <= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'leq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) <= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'leq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) <= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'leq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) >= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'geq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) >= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'geq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) >= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'geq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) >= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'geq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) >= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'2var_o3'//tab//'geq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
   end subroutine emit_2var_o3
end program gen_auto_diff_r2_oracles
