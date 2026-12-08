! SPDX-License-Identifier: GPL-3.0-or-later
! MESA 26.4.1 auto_diff_real_tdc_module Round-2 IEEE-754 hex oracle driver.

program gen_auto_diff_tdc_r2_oracles
   use auto_diff_r2_common
   implicit none
   character(len=512) :: out_path, mesa_dir
   type(grid_data) :: g
   integer :: u, narg

   narg = command_argument_count()
   if (narg < 1) then
      out_path = 'mesa_26_4_1_auto_diff_tdc_r2_oracles.tsv'
   else
      call get_command_argument(1, out_path)
   end if

   call init_mesa_and_grid(mesa_dir, g)
   open(newunit=u, file=trim(out_path), status='replace', action='write')
   call emit_tsv_header(u, mesa_dir, 'SPYRES upstream Fortran MESA 26.4.1 auto_diff_real_tdc Round-2 hex oracles')
   write(u, '(A)') '# schema_seed: SEED<TAB>type<TAB>seed_id<TAB>val_hex<TAB>deriv_hexes'
   write(u, '(A)') '# schema_op: OP<TAB>type<TAB>op<TAB>arg_a<TAB>arg_b<TAB>val_hex<TAB>deriv_hexes'
   write(u, '(A)') '# schema_cmp: CMP<TAB>type<TAB>op<TAB>bits_matrix'
   call emit_common_tables(u, g)
   call emit_tdc(u, g)
   close(u)
contains

   subroutine emit_tdc(u, g)
      use auto_diff_r2_common
      use auto_diff_real_tdc_module
      implicit none
      integer, intent(in) :: u
      type(grid_data), intent(in) :: g
      type(auto_diff_real_tdc) :: xs(N_SEEDS), res
      integer :: ix, iy, ip, k, lane
      integer, parameter :: assign_ix(5) = [1, 2, 14, 16, 17]
      character(len=289) :: mbuf
      real(dp) :: vec(68)
      character(len=1) :: tab
      tab = achar(9)

      do ix = 1, N_SEEDS
      xs(ix)%val = g%seed_val(ix)
      call seed_d1(ix, 1, xs(ix)%d1val1)
      do lane = 1, 33
         call seed_d1(ix, lane + 1, xs(ix)%d1Array(lane))
         xs(ix)%d1val1_d1Array(lane) = seed_ho(ix, lane)
      end do
         vec(1) = xs(ix)%val; vec(2) = xs(ix)%d1val1
         vec(3:35) = xs(ix)%d1Array(1:33); vec(36:68) = xs(ix)%d1val1_d1Array(1:33)
         call write_seed_vec(u, 'tdc', ix - 1, vec)
      end do

      do ix = 1, N_SEEDS
         res = -xs(ix)
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'unary_minus', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = abs(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'abs', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sqrt(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'sqrt', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = exp(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'exp', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'log', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_log(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'safe_log', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log10(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'log10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_log10(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'safe_log10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sin(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'sin', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = cos(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'cos', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tan(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'tan', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sinh(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'sinh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = cosh(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'cosh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tanh(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'tanh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asin(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'asin', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = acos(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'acos', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atan(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'atan', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asinh(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'asinh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         if (ix == 17) cycle
         res = acosh(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'acosh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atanh(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'atanh', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow2(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'pow2', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow3(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'pow3', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow4(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'pow4', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow5(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'pow5', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow6(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'pow6', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow7(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'pow7', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sign(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'sign', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = safe_sqrt(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'safe_sqrt', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = expm1(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'expm1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = exp10(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'exp10', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = powm1(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'powm1', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log1p(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'log1p', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = log2(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'log2', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = sinpi(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'sinpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         ! Skip +-Inf (invalid periodic trig) and ix==16/17 (val/d1val1=NaN: GCC
         ! emits mulpd(-pi) on d1val1_d1Array(1:32) vs xorpd on (33) at 0x60e0/0x6125).
         if (ix == 14 .or. ix == 15 .or. ix == 16 .or. ix == 17) cycle
         res = cospi(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'cospi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = tanpi(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'tanpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = asinpi(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'asinpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = acospi(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'acospi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = atanpi(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'atanpi', ix - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = pow8(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'pow8', ix - 1, vec)
      end do
      do ip = 1, N_MUPARAM
         ix = mod(2 * ip - 1, N_SEEDS) + 1
         res = make_unop(xs(ix), g%mu_val(ip), g%mu_d1x(ip), g%mu_d2x(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'make_unop', ix - 1, ip - 1, vec)
      end do
      do ix = 1, N_SEEDS
         res = differentiate_1(xs(ix))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'differentiate_1', ix - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) + xs(g%bin_sy(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'add', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) - xs(g%bin_sy(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'sub', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) * xs(g%bin_sy(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'mul', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = xs(g%bin_sx(ip)) / xs(g%bin_sy(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'div', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = pow(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'pow', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = max(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'max', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = min(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'min', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_BINPAIRS
         res = dim(xs(g%bin_sx(ip)), xs(g%bin_sy(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'dim', g%bin_sx(ip) - 1, g%bin_sy(ip) - 1, vec)
      end do
      do ip = 1, N_MBPARAM
         ix = g%bin_sx(ip); iy = g%bin_sy(ip)
         res = make_binop(xs(ix), xs(iy), g%mb_val(ip), g%mb_d1x(ip), g%mb_d1y(ip), g%mb_d2x(ip), g%mb_d1xy(ip), g%mb_d2y(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'make_binop', ip - 1, ip - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) + g%rgrid(g%re_ir(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'add_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) + xs(g%re_sx(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'add_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) - g%rgrid(g%re_ir(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'sub_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) - xs(g%re_sx(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'sub_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) * g%rgrid(g%re_ir(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'mul_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) * xs(g%re_sx(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'mul_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = xs(g%re_sx(ip)) / g%rgrid(g%re_ir(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'div_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = g%rgrid(g%re_ir(ip)) / xs(g%re_sx(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'div_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = pow(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'pow_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = pow(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'pow_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = max(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'max_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = max(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'max_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = min(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'min_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = min(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'min_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_REPAIRS
         res = dim(xs(g%re_sx(ip)), g%rgrid(g%re_ir(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'dim_self_real', g%re_sx(ip) - 1, g%re_ir(ip) - 1, vec)
         res = dim(g%rgrid(g%re_ir(ip)), xs(g%re_sx(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'dim_real_self', g%re_ir(ip) - 1, g%re_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) + g%igrid(g%in_ii(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'add_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) + xs(g%in_sx(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'add_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) - g%igrid(g%in_ii(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'sub_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) - xs(g%in_sx(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'sub_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) * g%igrid(g%in_ii(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'mul_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) * xs(g%in_sx(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'mul_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = xs(g%in_sx(ip)) / g%igrid(g%in_ii(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'div_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = g%igrid(g%in_ii(ip)) / xs(g%in_sx(ip))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'div_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = pow(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'pow_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = pow(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'pow_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = max(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'max_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = max(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'max_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = min(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'min_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = min(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'min_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, N_INPAIRS
         res = dim(xs(g%in_sx(ip)), g%igrid(g%in_ii(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'dim_self_int', g%in_sx(ip) - 1, g%in_ii(ip) - 1, vec)
         res = dim(g%igrid(g%in_ii(ip)), xs(g%in_sx(ip)))
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op2_vec(u, 'tdc', 'dim_int_self', g%in_ii(ip) - 1, g%in_sx(ip) - 1, vec)
      end do
      do ip = 1, 5
         ix = assign_ix(ip)
         res = xs(17)
         res = xs(ix)
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'assign_from_self', ix - 1, vec)
      end do
      do ip = 1, N_RGRID
         res = xs(17)
         res = g%rgrid(ip)
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'assign_from_real_dp', ip - 1, vec)
      end do
      do ip = 1, N_IGRID
         res = xs(17)
         res = g%igrid(ip)
         vec(1) = res%val; vec(2) = res%d1val1
         vec(3:35) = res%d1Array(1:33); vec(36:68) = res%d1val1_d1Array(1:33)
         call write_op1_vec(u, 'tdc', 'assign_from_int', ip - 1, vec)
      end do
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) == xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'equal_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) == g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'equal_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) == xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'equal_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) == g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'equal_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) == xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'equal_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) /= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'neq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) /= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'neq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) /= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'neq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) /= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'neq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) /= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'neq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) > xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'greater_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) > g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'greater_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) > xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'greater_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) > g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'greater_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) > xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'greater_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) < xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'less_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) < g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'less_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) < xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'less_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) < g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'less_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) < xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'less_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) <= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'leq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) <= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'leq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) <= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'leq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) <= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'leq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) <= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'leq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_SEEDS
         k = k + 1; if (xs(ix) >= xs(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'geq_self'//tab//mbuf(1:N_SEEDS*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_RGRID
         k = k + 1; if (xs(ix) >= g%rgrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'geq_self_real'//tab//mbuf(1:N_SEEDS*N_RGRID)
      k = 0
      do iy = 1, N_RGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%rgrid(iy) >= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'geq_real_self'//tab//mbuf(1:N_RGRID*N_SEEDS)
      k = 0
      do ix = 1, N_SEEDS; do iy = 1, N_IGRID
         k = k + 1; if (xs(ix) >= g%igrid(iy)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'geq_self_int'//tab//mbuf(1:N_SEEDS*N_IGRID)
      k = 0
      do iy = 1, N_IGRID; do ix = 1, N_SEEDS
         k = k + 1; if (g%igrid(iy) >= xs(ix)) then; mbuf(k:k) = '1'; else; mbuf(k:k) = '0'; end if
      end do; end do
      write(u, '(A)') 'CMP'//tab//'tdc'//tab//'geq_int_self'//tab//mbuf(1:N_IGRID*N_SEEDS)
   end subroutine emit_tdc
end program gen_auto_diff_tdc_r2_oracles
