! SPDX-License-Identifier: GPL-3.0-or-later
! Generate wide MESA 26.4.1 IEEE-754 Z16.16 hex oracle vectors (#1556)
! covering every option, regime, helper, and IEEE edge input across:
!   turb:          set_MLT, set_semiconvection, set_thermohaline, set_TDC
!   mlt:           calc_MLT
!   semiconvection: calc_semiconvection
!   thermohaline:  get_D_thermohaline (get_diff_coeffs, numu,
!                  analytical_estimate_th, NR, thermohaline_rhs)
!   tdc:           get_TDC_solution, bracket_plus_Newton_search
!   tdc_support:   set_Y, safe_tanh, convert, unconvert, eval_xis,
!                  flux_limiter_function, eval_Af, compute_Q,
!                  Q_bisection_search, dQdZ_bisection_search, Af_bisection_search

program gen_turb_r2_oracles
   use, intrinsic :: iso_fortran_env, only: int64, f90_compiler_version => compiler_version
   use math_lib, only: MATH_BACKEND, math_init
   use auto_diff, only: auto_diff_real_star_order1, auto_diff_real_tdc, assignment(=), operator(+), operator(-), operator(*), operator(/)
   use const_def, only: dp, crad, clight, boltz_sigma, pi, lsun, msun, rsun, standard_cgrav, no_mixing, convective_mixing, semiconvective_mixing, thermohaline_mixing
   use const_lib, only: const_init
   use chem_def, only: chem_isos
   use chem_lib, only: chem_init, chem_get_iso_id
   use turb, only: set_MLT, set_semiconvection, set_thermohaline, set_TDC
   use mlt, only: calc_MLT
   use semiconvection, only: calc_semiconvection
   use thermohaline, only: get_D_thermohaline
   use tdc, only: get_TDC_solution
   use tdc_support, only: tdc_info, set_Y, safe_tanh, convert, unconvert, eval_xis, eval_Af, compute_Q, Q_bisection_search, dQdZ_bisection_search, Af_bisection_search
   implicit none

   integer, parameter :: BUF_LEN = 32768
   integer, parameter :: NL = 5
   character(len=512) :: mesa_dir, out_path, sdk_ver, mesa_ver, fflags_str
   integer :: ierr, u, rc
   real(dp) :: pos_zero, neg_zero, pos_sub, neg_sub, pos_tiny, neg_tiny
   real(dp) :: pos_huge, neg_huge, pos_inf, neg_inf, qnan, neg_qnan, pay_nan

   pos_zero = transfer(int(z'0000000000000000', kind=int64), 0.0_dp)
   neg_zero = transfer(int(z'8000000000000000', kind=int64), 0.0_dp)
   pos_sub  = transfer(int(z'0000000000000001', kind=int64), 0.0_dp)
   neg_sub  = transfer(int(z'8000000000000001', kind=int64), 0.0_dp)
   pos_tiny = transfer(int(z'0010000000000000', kind=int64), 0.0_dp)
   neg_tiny = transfer(int(z'8010000000000000', kind=int64), 0.0_dp)
   pos_huge = transfer(int(z'7FEFFFFFFFFFFFFF', kind=int64), 0.0_dp)
   neg_huge = transfer(int(z'FFEFFFFFFFFFFFFF', kind=int64), 0.0_dp)
   pos_inf  = transfer(int(z'7FF0000000000000', kind=int64), 0.0_dp)
   neg_inf  = transfer(int(z'FFF0000000000000', kind=int64), 0.0_dp)
   qnan     = transfer(int(z'7FF8000000000000', kind=int64), 0.0_dp)
   neg_qnan = transfer(int(z'FFF8000000000000', kind=int64), 0.0_dp)
   pay_nan  = transfer(int(z'7FF8000000001234', kind=int64), 0.0_dp)

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)
   if (command_argument_count() >= 1) then
      call get_command_argument(1, out_path)
   else
      out_path = 'mesa_26_4_1_turb_r2_oracles.tsv'
   end if

   ierr = 0
   call const_init(mesa_dir, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   call read_ver(mesa_dir, mesa_ver)

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'
   write(u, '(A)') '# SPYRES MESA 26.4.1 turb wide R2 oracle vectors (#1556)'
   write(u, '(A)') '# mesa_version: ' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version: ' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend: ' // trim(adjustl(MATH_BACKEND))
   write(u, '(A)') '# compiler: ' // trim(f90_compiler_version())
   write(u, '(A)') '# fflags: ' // trim(adjustl(fflags_str))
   write(u, '(A)') 'kind' // char(9) // 'case_id' // char(9) // 'meta' // char(9) // &
      'in_hex' // char(9) // 'out_hex'

   rc = 0
   call emit_tdc_support_scalars(u, rc)
   call emit_tdc_support_physics(u, rc)
   call emit_tdc_sol_and_set(u, rc)
   call emit_mlt(u, rc)
   call emit_semiconvection(u, rc)
   call emit_thermohaline(u, rc)

   close(u)
   write(*, '(A,I0,A)') 'Wrote ', rc, ' turb R2 oracle rows.'

contains

   subroutine read_ver(mdir, ver_str)
      character(len=*), intent(in) :: mdir
      character(len=*), intent(out) :: ver_str
      integer :: vu, ios
      ver_str = 'r26.4.1'
      open(newunit=vu, file=trim(mdir) // '/data/version_number', status='old', action='read', iostat=ios)
      if (ios == 0) then
         read(vu, '(A)', iostat=ios) ver_str
         close(vu)
         if (len_trim(ver_str) > 0 .and. ver_str(1:1) /= 'r') then
            ver_str = 'r' // trim(adjustl(ver_str))
         end if
      end if
   end subroutine read_ver

   function fhex(x) result(s)
      real(dp), intent(in) :: x
      character(len=16) :: s
      integer(int64) :: iv
      iv = transfer(x, 0_int64)
      write(s, '(Z16.16)') iv
   end function fhex

   subroutine push_hex(buf, npos, x)
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: npos
      real(dp), intent(in) :: x
      if (npos > 0) then
         npos = npos + 1
         buf(npos:npos) = ','
      end if
      buf(npos+1:npos+16) = fhex(x)
      npos = npos + 16
   end subroutine push_hex

   subroutine push_star(buf, npos, x)
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: npos
      type(auto_diff_real_star_order1), intent(in) :: x
      integer :: i
      call push_hex(buf, npos, x%val)
      do i = 1, NL
         call push_hex(buf, npos, x%d1Array(i))
      end do
   end subroutine push_star

   subroutine push_tdc(buf, npos, x)
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: npos
      type(auto_diff_real_tdc), intent(in) :: x
      integer :: i
      call push_hex(buf, npos, x%val)
      call push_hex(buf, npos, x%d1val1)
      do i = 1, NL
         call push_hex(buf, npos, x%d1Array(i))
      end do
      do i = 1, NL
         call push_hex(buf, npos, x%d1val1_d1Array(i))
      end do
   end subroutine push_tdc

   function mk_star(v, d1, d2, d3, d4, d5) result(x)
      real(dp), intent(in) :: v, d1, d2, d3, d4, d5
      type(auto_diff_real_star_order1) :: x
      x%val = v
      x%d1Array = 0.0_dp
      x%d1Array(1) = d1
      x%d1Array(2) = d2
      x%d1Array(3) = d3
      x%d1Array(4) = d4
      x%d1Array(5) = d5
   end function mk_star

   function mk_tdc(v, dv1, d1, d2, d3, d4, d5, dd1, dd2, dd3, dd4, dd5) result(x)
      real(dp), intent(in) :: v, dv1, d1, d2, d3, d4, d5, dd1, dd2, dd3, dd4, dd5
      type(auto_diff_real_tdc) :: x
      x%val = v
      x%d1val1 = dv1
      x%d1Array = 0.0_dp
      x%d1Array(1) = d1
      x%d1Array(2) = d2
      x%d1Array(3) = d3
      x%d1Array(4) = d4
      x%d1Array(5) = d5
      x%d1val1_d1Array = 0.0_dp
      x%d1val1_d1Array(1) = dd1
      x%d1val1_d1Array(2) = dd2
      x%d1val1_d1Array(3) = dd3
      x%d1val1_d1Array(4) = dd4
      x%d1val1_d1Array(5) = dd5
   end function mk_tdc

   subroutine write_row(unit_no, row_cnt, kind, cid, meta, inb, n_in, outb, n_out)
      integer, intent(in) :: unit_no, n_in, n_out
      integer, intent(inout) :: row_cnt
      character(len=*), intent(in) :: kind, cid, meta, inb, outb
      write(unit_no, '(A)') trim(kind) // char(9) // trim(cid) // char(9) // trim(meta) // char(9) // &
         inb(1:n_in) // char(9) // outb(1:n_out)
      row_cnt = row_cnt + 1
   end subroutine write_row

   subroutine push_info(buf, npos, info)
      character(len=*), intent(inout) :: buf
      integer, intent(inout) :: npos
      type(tdc_info), intent(in) :: info
      call push_hex(buf, npos, info%mixing_length_alpha)
      call push_hex(buf, npos, info%TDC_alpha_C)
      call push_hex(buf, npos, info%TDC_alpha_S)
      call push_hex(buf, npos, info%TDC_alpha_D)
      call push_hex(buf, npos, info%TDC_alpha_R)
      call push_hex(buf, npos, info%TDC_alpha_Pt)
      call push_hex(buf, npos, info%dt)
      call push_hex(buf, npos, info%e)
      call push_tdc(buf, npos, info%A0)
      call push_tdc(buf, npos, info%c0)
      call push_tdc(buf, npos, info%L)
      call push_tdc(buf, npos, info%L0)
      call push_tdc(buf, npos, info%gradL)
      call push_tdc(buf, npos, info%grada)
      call push_star(buf, npos, info%T)
      call push_star(buf, npos, info%rho)
      call push_star(buf, npos, info%dV)
      call push_star(buf, npos, info%Cp)
      call push_star(buf, npos, info%kap)
      call push_star(buf, npos, info%Hp)
      call push_star(buf, npos, info%Gamma)
      call push_star(buf, npos, info%Eq_div_w)
      call push_star(buf, npos, info%P)
      call push_star(buf, npos, info%h)
   end subroutine push_info

   function build_tdc_info( &
         r_val, T_val, rho_val, P_val, Cp_val, kap_val, Hp_val, gradr_val, grada_val, gradL_val, &
         dV_val, eq_val, energy_val, conv0, alpha, ad, ar, apt, ac, as, dt_val, &
         corr, flim, rep) result(info)
      real(dp), intent(in) :: r_val, T_val, rho_val, P_val, Cp_val, kap_val, Hp_val, gradr_val, grada_val, gradL_val
      real(dp), intent(in) :: dV_val, eq_val, energy_val, conv0, alpha, ad, ar, apt, ac, as, dt_val
      logical, intent(in) :: corr, flim, rep
      type(tdc_info) :: info
      real(dp) :: grav_v, alpha_c, l_v, l0_v, c0_v
      type(auto_diff_real_star_order1) :: grav_s, T_s, rho_s, P_s, Cp_s, kap_s, Hp_s
      type(auto_diff_real_star_order1) :: gradr_s, grada_s, gradL_s, r_s, L_s, L0_s, c0_s
      type(auto_diff_real_star_order1) :: dV_s, eq_s, energy_s, h_s, lam_s
      type(auto_diff_real_star_order1), volatile :: Gamma_s, g_out, y_out, cv_out, d_out
      integer, volatile :: mix_t, ie_loc

      grav_v = standard_cgrav * msun / (r_val * r_val)
      grav_s = mk_star(grav_v, 1.0e-5_dp * grav_v, -2.0e-5_dp * grav_v, 0.0_dp, 3.0e-6_dp * grav_v, neg_zero)
      r_s    = mk_star(r_val, 0.1_dp * r_val, 0.0_dp, -0.05_dp * r_val, 1.0e-4_dp * r_val, neg_zero)
      T_s    = mk_star(T_val, 0.2_dp * T_val, 0.1_dp * T_val, 0.0_dp, -0.02_dp * T_val, neg_zero)
      rho_s  = mk_star(rho_val, -0.1_dp * rho_val, 0.3_dp * rho_val, 0.0_dp, 0.01_dp * rho_val, neg_zero)
      P_s    = mk_star(P_val, 0.15_dp * P_val, -0.25_dp * P_val, 0.05_dp * P_val, 0.0_dp, neg_zero)
      Cp_s   = mk_star(Cp_val, 0.05_dp * Cp_val, 0.0_dp, 0.1_dp * Cp_val, -0.03_dp * Cp_val, neg_zero)
      kap_s  = mk_star(kap_val, -0.07_dp * kap_val, 0.02_dp * kap_val, 0.0_dp, 0.04_dp * kap_val, neg_zero)
      Hp_s   = mk_star(Hp_val, 0.03_dp * Hp_val, -0.01_dp * Hp_val, 0.02_dp * Hp_val, 0.0_dp, neg_zero)
      gradr_s = mk_star(gradr_val, 0.4_dp, -0.2_dp, 0.1_dp, 0.05_dp, neg_zero)
      grada_s = mk_star(grada_val, -0.1_dp, 0.3_dp, 0.0_dp, 0.02_dp, neg_zero)
      gradL_s = mk_star(gradL_val, 0.0_dp, 0.25_dp, -0.15_dp, 0.08_dp, neg_zero)
      dV_s    = mk_star(dV_val, 1.0e-4_dp, -2.0e-4_dp, 3.0e-5_dp, 0.0_dp, neg_zero)
      eq_s    = mk_star(eq_val, 0.12_dp, -0.08_dp, 0.03_dp, 0.01_dp, neg_zero)
      energy_s = mk_star(energy_val, 0.1_dp * max(1.0_dp, abs(energy_val)), -0.05_dp, 0.0_dp, 0.02_dp, neg_zero)
      h_s = energy_s + P_s / rho_s

      lam_s = alpha * Hp_s
      Gamma_s = mk_star(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
      g_out = gradr_s
      y_out = gradr_s - gradL_s
      cv_out = Gamma_s
      d_out = Gamma_s
      mix_t = no_mixing
      ie_loc = 0
      call set_MLT('Cox', alpha, 0.0_dp, 0.0_dp, &
         mk_star(1.0_dp, 0.01_dp, -0.02_dp, 0.0_dp, 0.03_dp, neg_zero), &
         mk_star(1.0_dp, -0.01_dp, 0.02_dp, 0.0_dp, -0.03_dp, neg_zero), &
         Cp_s, grav_s, lam_s, rho_s, P_s, T_s, kap_s, gradr_s, grada_s, gradL_s, &
         Gamma_s, g_out, y_out, cv_out, d_out, mix_t, 1.0e99_dp, ie_loc)

      L_s = 64.0_dp * pi * boltz_sigma * T_s * T_s * T_s * T_s * grav_s * r_s * r_s * gradr_s / (3.0_dp * P_s * kap_s)
      alpha_c = 0.5_dp * sqrt(2.0_dp / 3.0_dp)
      c0_s = ac * alpha * alpha_c * rho_s * Cp_s * T_s * 4.0_dp * pi * r_s * r_s
      L0_s = (L_s / gradr_s)
      info%report = rep
      info%include_mlt_corr_to_TDC = corr
      info%use_TDC_enthalpy_flux_limiter = flim
      info%mixing_length_alpha = alpha
      info%TDC_alpha_C = ac
      info%TDC_alpha_S = as
      info%TDC_alpha_D = ad
      info%TDC_alpha_R = ar
      info%TDC_alpha_Pt = apt
      info%dt = dt_val
      info%e = energy_val
      info%A0 = convert(mk_star(conv0 / sqrt(2.0_dp / 3.0_dp), 1.0_dp, -0.5_dp, 0.25_dp, 0.0_dp, neg_zero))
      info%c0 = convert(c0_s)
      info%L = convert(L_s)
      info%L0 = convert(L0_s)
      info%gradL = convert(gradL_s)
      info%grada = convert(grada_s)
      info%T = T_s
      info%rho = rho_s
      info%dV = dV_s
      info%Cp = Cp_s
      info%kap = kap_s
      info%Hp = Hp_s
      info%Gamma = Gamma_s
      info%Eq_div_w = eq_s
      info%P = P_s
      info%h = h_s
   end function build_tdc_info

   subroutine emit_tdc_support_scalars(unit_no, row_cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: row_cnt
      real(dp) :: vals(21)
      type(auto_diff_real_tdc) :: z, res
      type(auto_diff_real_star_order1) :: s_in, s_out
      character(len=BUF_LEN) :: inb, outb
      character(len=64) :: cid, meta
      integer :: nin, nout, iv, iy
      logical :: ypos

      vals = (/ -100.0_dp, -50.0001_dp, -50.0_dp, -10.0_dp, -1.0_dp, -1.0e-8_dp, &
                neg_sub, neg_zero, pos_zero, pos_sub, 1.0e-8_dp, 1.0_dp, 10.0_dp, &
                50.0_dp, 50.0001_dp, 100.0_dp, pos_tiny, neg_tiny, pos_inf, neg_inf, qnan /)

      ! set_Y
      do iv = 1, size(vals)
         z = mk_tdc(vals(iv), 1.0_dp, 0.25_dp, -0.5_dp, 1.5_dp, -0.125_dp, neg_zero, &
                    0.75_dp, -1.25_dp, 0.5_dp, 2.0_dp, neg_zero)
         do iy = 1, 2
            ypos = (iy == 1)
            ! Avoid overflow? No, exp(700) / exp(Inf) = Inf in CRMATH without crash!
            res = set_Y(ypos, z)
            nin = 0; nout = 0
            call push_tdc(inb, nin, z)
            call push_tdc(outb, nout, res)
            write(cid, '(A,I0,A,I0)') 'setY_', iv, '_', iy
            if (ypos) then
               meta = 'ypos=1'
            else
               meta = 'ypos=0'
            end if
            call write_row(unit_no, row_cnt, 'TDCS_Y', cid, meta, inb, nin, outb, nout)
         end do
      end do
      ! Extra NaN payload + huge for set_Y & safe_tanh
      z = mk_tdc(pay_nan, neg_zero, qnan, -0.25_dp, pos_inf, neg_inf, neg_zero, &
                 neg_qnan, 0.5_dp, pay_nan, 0.0_dp, neg_zero)
      res = set_Y(.false., z)
      nin = 0; nout = 0
      call push_tdc(inb, nin, z)
      call push_tdc(outb, nout, res)
      call write_row(unit_no, row_cnt, 'TDCS_Y', 'setY_paynan', 'ypos=0', inb, nin, outb, nout)

      ! safe_tanh
      do iv = 1, size(vals)
         z = mk_tdc(vals(iv), 1.25_dp, -0.5_dp, 0.75_dp, 2.0_dp, -1.5_dp, neg_zero, &
                    -0.25_dp, 1.0_dp, -1.5_dp, 0.5_dp, neg_zero)
         res = safe_tanh(z)
         nin = 0; nout = 0
         call push_tdc(inb, nin, z)
         call push_tdc(outb, nout, res)
         write(cid, '(A,I0)') 'stanh_', iv
         call write_row(unit_no, row_cnt, 'TDCS_TANH', cid, '-', inb, nin, outb, nout)
      end do
      z = mk_tdc(neg_qnan, -0.5_dp, pay_nan, pos_huge, neg_huge, pos_tiny, neg_zero, &
                 0.125_dp, -0.25_dp, qnan, pos_inf, neg_zero)
      res = safe_tanh(z)
      nin = 0; nout = 0
      call push_tdc(inb, nin, z)
      call push_tdc(outb, nout, res)
      call write_row(unit_no, row_cnt, 'TDCS_TANH', 'stanh_edge', '-', inb, nin, outb, nout)

      ! convert & unconvert
      do iv = 1, 7
         select case (iv)
         case (1); s_in = mk_star(1.5_dp, -0.25_dp, 0.5_dp, 1.0_dp, -2.0_dp, neg_zero)
         case (2); s_in = mk_star(neg_zero, pos_sub, neg_sub, pos_tiny, neg_tiny, neg_zero)
         case (3); s_in = mk_star(pos_huge, 1.0_dp, -1.0_dp, pos_inf, neg_inf, neg_zero)
         case (4); s_in = mk_star(neg_inf, 0.0_dp, 0.5_dp, qnan, -0.5_dp, neg_zero)
         case (5); s_in = mk_star(qnan, 1.0_dp, -2.0_dp, pay_nan, neg_zero, pos_zero)
         case (6); s_in = mk_star(pay_nan, neg_qnan, pos_sub, neg_huge, 3.5_dp, neg_zero)
         case default; s_in = mk_star(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
         end select
         res = convert(s_in)
         nin = 0; nout = 0
         call push_star(inb, nin, s_in)
         call push_tdc(outb, nout, res)
         write(cid, '(A,I0)') 'conv_', iv
         call write_row(unit_no, row_cnt, 'TDCS_CONV', cid, 'dir=C', inb, nin, outb, nout)

         z = mk_tdc(s_in%val, 2.0_dp, s_in%d1Array(1), s_in%d1Array(2), s_in%d1Array(3), &
                    s_in%d1Array(4), s_in%d1Array(5), -0.5_dp, 1.25_dp, qnan, pos_inf, neg_zero)
         s_out = unconvert(z)
         nin = 0; nout = 0
         call push_tdc(inb, nin, z)
         call push_star(outb, nout, s_out)
         write(cid, '(A,I0)') 'unconv_', iv
         call write_row(unit_no, row_cnt, 'TDCS_CONV', cid, 'dir=U', inb, nin, outb, nout)
      end do
   end subroutine emit_tdc_support_scalars

   subroutine emit_tdc_support_physics(unit_no, row_cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: row_cnt
      type(tdc_info) :: info
      type(auto_diff_real_tdc) :: Y, xi0, xi1, xi2, Q, A0, Zlb, Zub
      type(auto_diff_real_tdc), volatile :: Af, Zout
      character(len=BUF_LEN) :: inb, outb
      character(len=128) :: cid, meta
      integer :: nin, nout, i
      integer, volatile :: ie
      logical, volatile :: has_r
      real(dp) :: yvals(12), x_scale, l_base, c0_v, r_v, T_v, rho_v, P_v, Cp_v, kap_v, Hp_v

      r_v = rsun
      T_v = 1.0e5_dp
      rho_v = 1.0e-5_dp
      P_v = rho_v * T_v * 1.380649e-16_dp / 1.6726219e-24_dp
      Cp_v = 2.0e8_dp
      kap_v = 1.0_dp
      Hp_v = P_v / (rho_v * standard_cgrav * msun / (r_v * r_v))

      ! 1. eval_xis & flux_limiter_function across linear (<0.95), transition [0.95, 1.0), saturated (>=1.0), and off
      ! X = (Cp*T/h)*alpha*TDC_alpha_S * 0.5 * Y; set energy=0 so Cp*T/h ~ Cp*T/(P/rho) ~ 2.5
      ! Then for alpha=2, alpha_S=1, X ~ 2.5 * Y -> Y in {0.1, 0.35, 0.388, 0.399, 0.5, 2.0} hits all 3 flux limiter regions!
      yvals = (/ -1.0_dp, -0.2_dp, 0.0_dp, 0.1_dp, 0.35_dp, 0.382_dp, 0.390_dp, 0.398_dp, 0.45_dp, 1.2_dp, pos_inf, qnan /)
      do i = 1, 12
         info = build_tdc_info(r_v, T_v, rho_v, P_v, Cp_v, kap_v, Hp_v, 0.55_dp, 0.4_dp, 0.4_dp, &
            1.0e-3_dp, 0.05_dp, 1.0e12_dp, 1.0e5_dp, 2.0_dp, 1.0_dp, 0.5_dp, 0.25_dp, 1.0_dp, 1.0_dp, 1.0e4_dp, &
            .true., (i /= 2 .and. i /= 11), .false.)
         if (i == 11) then
            ! Non-limiter positive & non-zero Eq_div_w/dV edge check
            Y = mk_tdc(pos_huge, 1.0_dp, 0.5_dp, -0.25_dp, 0.1_dp, 0.0_dp, neg_zero, 0.3_dp, -0.1_dp, 0.0_dp, 0.2_dp, neg_zero)
         else
            Y = mk_tdc(yvals(i), 1.0_dp, 0.25_dp, -0.125_dp, 0.05_dp, 0.0_dp, neg_zero, 0.15_dp, -0.05_dp, 0.02_dp, 0.0_dp, neg_zero)
         end if
         call eval_xis(info, Y, xi0, xi1, xi2)
         nin = 0; nout = 0
         call push_info(inb, nin, info)
         call push_tdc(inb, nin, Y)
         call push_tdc(outb, nout, xi0)
         call push_tdc(outb, nout, xi1)
         call push_tdc(outb, nout, xi2)
         write(cid, '(A,I0)') 'xis_', i
         write(meta, '(A,L1,A,L1)') 'corr=', info%include_mlt_corr_to_TDC, ';flim=', info%use_TDC_enthalpy_flux_limiter
         call write_row(unit_no, row_cnt, 'TDCS_XIS', cid, meta, inb, nin, outb, nout)
      end do
      ! Pure exact flux-limiter boundary test at X ~ 0.94, 0.95, 0.975, 0.9999, 1.0, 1.5 with clean powers of 2
      info = build_tdc_info(r_v, T_v, rho_v, P_v, 1.0_dp, kap_v, Hp_v, 0.55_dp, 0.4_dp, 0.4_dp, &
         0.0_dp, 0.0_dp, P_v/rho_v, 0.0_dp, 2.0_dp, 1.0_dp, 0.0_dp, 0.0_dp, 1.0_dp, 1.0_dp, 1.0e4_dp, &
         .false., .true., .false.)
      ! Here h = 2*(P/rho), Cp=1, T=T_v; set info%h = Cp*T directly so X = Y!
      info%h = info%Cp * info%T
      yvals(1:7) = (/ 0.94_dp, 0.95_dp, 0.975_dp, 0.9999_dp, 1.0_dp, 1.5_dp, qnan /)
      do i = 1, 7
         Y = mk_tdc(yvals(i), 1.0_dp, 0.5_dp, -0.25_dp, 0.125_dp, 0.0625_dp, neg_zero, 0.25_dp, -0.125_dp, 0.0_dp, 0.5_dp, neg_zero)
         call eval_xis(info, Y, xi0, xi1, xi2)
         nin = 0; nout = 0
         call push_info(inb, nin, info)
         call push_tdc(inb, nin, Y)
         call push_tdc(outb, nout, xi0)
         call push_tdc(outb, nout, xi1)
         call push_tdc(outb, nout, xi2)
         write(cid, '(A,I0)') 'xis_flim_', i
         call write_row(unit_no, row_cnt, 'TDCS_XIS', cid, 'corr=F;flim=T', inb, nin, outb, nout)
      end do

      ! 2. eval_Af covering J2 > 0, J2 == 0 (xi2 /= 0 and xi2 == 0), J2 < 0 (all atan root shifts!)
      do i = 1, 12
         A0 = mk_tdc(1.0e4_dp, 1.0_dp, 100.0_dp, -50.0_dp, 0.0_dp, 25.0_dp, neg_zero, 10.0_dp, -5.0_dp, 0.0_dp, 2.5_dp, neg_zero)
         select case (i)
         case (1) ! J2 > 0 moderate tanh
            xi0 = mk_tdc(1.0_dp, 0.5_dp, 0.1_dp, -0.2_dp, 0.0_dp, 0.05_dp, neg_zero, 0.01_dp, 0.02_dp, 0.0_dp, -0.01_dp, neg_zero)
            xi1 = mk_tdc(-0.1_dp, 0.25_dp, -0.05_dp, 0.1_dp, 0.0_dp, 0.0_dp, neg_zero, -0.02_dp, 0.01_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi2 = mk_tdc(-1.0e-5_dp, 1.0e-6_dp, 1.0e-7_dp, -2.0e-7_dp, 0.0_dp, 0.0_dp, neg_zero, 1.0e-8_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            x_scale = 1.0_dp
         case (2) ! J2 > 0 saturated tanh > 50
            xi0 = mk_tdc(1.0e8_dp, 1.0_dp, 10.0_dp, 0.0_dp, -5.0_dp, 0.0_dp, neg_zero, 1.0_dp, 0.0_dp, -0.5_dp, 0.0_dp, neg_zero)
            xi1 = mk_tdc(-1.0_dp, 0.1_dp, 0.2_dp, 0.0_dp, -0.1_dp, 0.0_dp, neg_zero, 0.05_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi2 = mk_tdc(-1.0e-4_dp, 1.0e-5_dp, 0.0_dp, 1.0e-6_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 1.0e-7_dp, 0.0_dp, 0.0_dp, neg_zero)
            x_scale = 1.0e4_dp
         case (3) ! J2 == 0, xi2 /= 0
            xi0 = mk_tdc(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi1 = mk_tdc(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi2 = mk_tdc(-1.0e-6_dp, 1.0e-7_dp, 1.0e-8_dp, -1.0e-8_dp, 0.0_dp, 0.0_dp, neg_zero, 1.0e-9_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            x_scale = 10.0_dp
         case (4) ! J2 == 0, xi2 == 0 -> Af = 0
            xi0 = mk_tdc(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi1 = mk_tdc(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi2 = mk_tdc(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            x_scale = 10.0_dp
         case (5) ! J2 < 0 normal root in (-pi/2, pi/2) -> root <= Jt4 -> returns positive Af
            A0  = mk_tdc(2.0_dp, 0.1_dp, 0.5_dp, -0.25_dp, 0.0_dp, 0.0_dp, neg_zero, 0.05_dp, -0.02_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi0 = mk_tdc(-1.0_dp, 0.5_dp, 0.1_dp, -0.2_dp, 0.0_dp, 0.0_dp, neg_zero, 0.02_dp, 0.01_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi1 = mk_tdc(0.2_dp, 0.1_dp, -0.05_dp, 0.05_dp, 0.0_dp, 0.0_dp, neg_zero, 0.01_dp, -0.01_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi2 = mk_tdc(-0.5_dp, -0.1_dp, 0.02_dp, 0.02_dp, 0.0_dp, 0.0_dp, neg_zero, -0.01_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            x_scale = 0.5_dp
         case (6) ! J2 < 0 decaying to 0 (Jt4 > root -> Af = 0)
            A0  = mk_tdc(2.0_dp, 0.1_dp, 0.5_dp, -0.25_dp, 0.0_dp, 0.0_dp, neg_zero, 0.05_dp, -0.02_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi0 = mk_tdc(-1.0_dp, 0.5_dp, 0.1_dp, -0.2_dp, 0.0_dp, 0.0_dp, neg_zero, 0.02_dp, 0.01_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi1 = mk_tdc(-0.2_dp, 0.1_dp, -0.05_dp, 0.05_dp, 0.0_dp, 0.0_dp, neg_zero, 0.01_dp, -0.01_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi2 = mk_tdc(-0.5_dp, -0.1_dp, 0.02_dp, 0.02_dp, 0.0_dp, 0.0_dp, neg_zero, -0.01_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            x_scale = 50.0_dp
         case (7) ! J2 < 0 root > pi/2 branch (xi1 > 0, y_for_atan < 0)
            A0  = mk_tdc(10.0_dp, 0.5_dp, 0.2_dp, -0.1_dp, 0.0_dp, 0.0_dp, neg_zero, 0.01_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi0 = mk_tdc(-5.0_dp, 0.5_dp, -0.1_dp, 0.2_dp, 0.0_dp, 0.0_dp, neg_zero, 0.02_dp, -0.01_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi1 = mk_tdc(2.5_dp, 0.3_dp, 0.1_dp, -0.1_dp, 0.0_dp, 0.0_dp, neg_zero, -0.01_dp, 0.02_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi2 = mk_tdc(-0.4_dp, -0.05_dp, 0.02_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.01_dp, 0.0_dp, 0.0_dp, neg_zero)
            x_scale = 1.0_dp
         case (8) ! J2 < 0 root < -pi/2 branch (xi1 < 0, y_for_atan > 0) -> triggers root + 2*pi
            A0  = mk_tdc(0.1_dp, 0.05_dp, 0.01_dp, -0.01_dp, 0.0_dp, 0.0_dp, neg_zero, 0.002_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi0 = mk_tdc(-2.0_dp, 0.2_dp, 0.1_dp, -0.05_dp, 0.0_dp, 0.0_dp, neg_zero, 0.01_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi1 = mk_tdc(-1.5_dp, 0.1_dp, -0.1_dp, 0.05_dp, 0.0_dp, 0.0_dp, neg_zero, -0.01_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi2 = mk_tdc(-1.0_dp, -0.1_dp, 0.05_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.01_dp, 0.0_dp, 0.0_dp, neg_zero)
            x_scale = 0.2_dp
         case (9) ! J2 < 0 negative root in [-pi/2, 0) -> triggers root + pi
            A0  = mk_tdc(1.0_dp, 0.1_dp, 0.1_dp, -0.1_dp, 0.0_dp, 0.0_dp, neg_zero, 0.01_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi0 = mk_tdc(-1.0_dp, 0.2_dp, 0.1_dp, -0.1_dp, 0.0_dp, 0.0_dp, neg_zero, 0.01_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi1 = mk_tdc(-0.5_dp, 0.1_dp, -0.1_dp, 0.1_dp, 0.0_dp, 0.0_dp, neg_zero, -0.01_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi2 = mk_tdc(-0.5_dp, -0.1_dp, 0.05_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.01_dp, 0.0_dp, 0.0_dp, neg_zero)
            x_scale = 0.5_dp
         case (10) ! J2 > 0 negative zero & subnormal
            A0  = mk_tdc(neg_zero, 0.0_dp, neg_zero, pos_sub, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, neg_zero, 0.0_dp, 0.0_dp, neg_zero)
            xi0 = mk_tdc(pos_sub, 0.0_dp, neg_zero, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi1 = mk_tdc(neg_zero, 1.0_dp, neg_zero, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi2 = mk_tdc(-1.0e-20_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            x_scale = 1.0_dp
         case (11) ! dt = tiny & Inf test
            xi0 = mk_tdc(2.0_dp, 0.5_dp, 0.1_dp, -0.2_dp, 0.0_dp, 0.0_dp, neg_zero, 0.02_dp, 0.01_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi1 = mk_tdc(pos_inf, 0.1_dp, 0.1_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi2 = mk_tdc(-0.1_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            x_scale = 1.0_dp
         case default ! NaN propagation
            xi0 = mk_tdc(qnan, 0.5_dp, 0.1_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi1 = mk_tdc(0.2_dp, 0.1_dp, 0.1_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            xi2 = mk_tdc(-0.5_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            x_scale = 1.0_dp
         end select
         Af = eval_Af(x_scale, A0, xi0, xi1, xi2)
         nin = 0; nout = 0
         call push_hex(inb, nin, x_scale)
         call push_tdc(inb, nin, A0)
         call push_tdc(inb, nin, xi0)
         call push_tdc(inb, nin, xi1)
         call push_tdc(inb, nin, xi2)
         call push_tdc(outb, nout, Af)
         write(cid, '(A,I0)') 'af_', i
         call write_row(unit_no, row_cnt, 'TDCS_AF', cid, '-', inb, nin, outb, nout)
      end do

      ! 3. compute_Q (corr true/false, flim true/false, Y > 0 / Y < 0 / NaN)
      do i = 1, 6
         info = build_tdc_info(r_v, T_v, rho_v, P_v, Cp_v, kap_v, Hp_v, &
            merge(0.55_dp, 0.30_dp, mod(i,2)==1), 0.4_dp, 0.4_dp, &
            1.0e-3_dp, 0.02_dp, 1.0e12_dp, 1.0e5_dp, 2.0_dp, 1.0_dp, 0.5_dp, 0.25_dp, 1.0_dp, 1.0_dp, 1.0e4_dp, &
            mod(i,2)==1, i >= 3, .false.)
         if (i <= 2) then
            Y = mk_tdc(0.15_dp, 1.0_dp, 0.1_dp, -0.2_dp, 0.05_dp, 0.0_dp, neg_zero, 0.02_dp, -0.01_dp, 0.0_dp, 0.0_dp, neg_zero)
         else if (i <= 4) then
            Y = mk_tdc(-0.05_dp, 1.0_dp, -0.1_dp, 0.2_dp, 0.0_dp, 0.03_dp, neg_zero, -0.02_dp, 0.01_dp, 0.0_dp, 0.0_dp, neg_zero)
         else if (i == 5) then
            Y = mk_tdc(0.45_dp, 1.0_dp, 0.2_dp, -0.1_dp, 0.05_dp, 0.0_dp, neg_zero, 0.05_dp, -0.02_dp, 0.0_dp, 0.0_dp, neg_zero)
         else
            Y = mk_tdc(qnan, 1.0_dp, 0.2_dp, -0.1_dp, 0.0_dp, 0.0_dp, neg_zero, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         end if
         call compute_Q(info, Y, Q, Af)
         nin = 0; nout = 0
         call push_info(inb, nin, info)
         call push_tdc(inb, nin, Y)
         call push_tdc(outb, nout, Q)
         call push_tdc(outb, nout, Af)
         write(cid, '(A,I0)') 'compq_', i
         write(meta, '(A,L1,A,L1)') 'corr=', info%include_mlt_corr_to_TDC, ';flim=', info%use_TDC_enthalpy_flux_limiter
         call write_row(unit_no, row_cnt, 'TDCS_Q', cid, meta, inb, nin, outb, nout)
      end do

      ! 4. Q_bisection_search, dQdZ_bisection_search, Af_bisection_search
      info = build_tdc_info(r_v, T_v, rho_v, P_v, Cp_v, kap_v, Hp_v, 0.55_dp, 0.4_dp, 0.4_dp, &
         0.0_dp, 0.0_dp, 1.0e12_dp, 1.0e5_dp, 2.0_dp, 1.0_dp, 0.5_dp, 0.25_dp, 1.0_dp, 1.0_dp, 1.0e4_dp, &
         .true., .false., .false.)
      ! Valid Y > 0 Q_bisection
      Zlb = mk_tdc(-100.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
      Zub = mk_tdc(100.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
      Zout = mk_tdc(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
      ie = 0
      nin = 0; call push_info(inb, nin, info); call push_tdc(inb, nin, Zlb); call push_tdc(inb, nin, Zub)
      call Q_bisection_search(info, .true., Zlb, Zub, Zout, ie)
      nout = 0; call push_tdc(outb, nout, Zlb); call push_tdc(outb, nout, Zub); call push_tdc(outb, nout, Zout)
      write(meta, '(A,I0)') 'corr=T;flim=F;ypos=1;ierr=', ie
      call write_row(unit_no, row_cnt, 'TDCS_QBIS', 'qbis_pos', meta, inb, nin, outb, nout)

      ! Invalid non-bracketing Q_bisection (Zlb=-100, Zub=-99 -> same sign)
      Zlb = mk_tdc(-100.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
      Zub = mk_tdc(-99.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
      Zout = mk_tdc(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
      ie = 0
      nin = 0; call push_info(inb, nin, info); call push_tdc(inb, nin, Zlb); call push_tdc(inb, nin, Zub)
      call Q_bisection_search(info, .true., Zlb, Zub, Zout, ie)
      nout = 0; call push_tdc(outb, nout, Zlb); call push_tdc(outb, nout, Zub); call push_tdc(outb, nout, Zout)
      write(meta, '(A,I0)') 'corr=T;flim=F;ypos=1;ierr=', ie
      call write_row(unit_no, row_cnt, 'TDCS_QBIS', 'qbis_nobracket', meta, inb, nin, outb, nout)

      ! Negative-Y Af_bisection & dQdZ_bisection & Q_bisection (subadiabatic Case 3 regime: gradr = 0.25, high conv0!)
      info = build_tdc_info(r_v, T_v, rho_v, P_v, Cp_v, kap_v, Hp_v, 0.25_dp, 0.4_dp, 0.4_dp, &
         0.0_dp, 0.0_dp, 1.0e12_dp, 1.0e7_dp, 2.0_dp, 1.0_dp, 0.5_dp, 0.25_dp, 1.0_dp, 1.0_dp, 1.0e1_dp, &
         .true., .false., .false.)
      ! Af_bisection valid Case 3: [-100, 100]
      Zlb = mk_tdc(-100.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
      Zub = mk_tdc(100.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
      Zout = mk_tdc(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
      Af = Zout
      ie = 0
      nin = 0; call push_info(inb, nin, info); call push_tdc(inb, nin, Zlb); call push_tdc(inb, nin, Zub)
      call Af_bisection_search(info, Zlb, Zub, Zout, Af, ie)
      nout = 0; call push_tdc(outb, nout, Zout); call push_tdc(outb, nout, Af)
      write(meta, '(A,I0)') 'corr=T;flim=F;ierr=', ie
      call write_row(unit_no, row_cnt, 'TDCS_AFBIS', 'afbis_case3', meta, inb, nin, outb, nout)

      ! dQdZ_bisection on [Zlb, Z0] where Af > 0!
      if (ie == 0) then
         Zub = Zout
         Zout = mk_tdc(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
         has_r = .false.
         nin = 0; call push_info(inb, nin, info); call push_tdc(inb, nin, Zlb); call push_tdc(inb, nin, Zub)
         call dQdZ_bisection_search(info, Zlb, Zub, Zout, has_r)
         nout = 0; call push_tdc(outb, nout, Zout)
         write(meta, '(A,L1)') 'corr=T;flim=F;has_root=', has_r
         call write_row(unit_no, row_cnt, 'TDCS_DQDZ', 'dqdz_case3', meta, inb, nin, outb, nout)
      end if

      ! Af_bisection ierr=1 (Af(Zub) > 0: small Zub = -50) & ierr=2 (Af(Zlb) == 0: large Zlb = 50)
      Zub = mk_tdc(-50.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
      Zout = mk_tdc(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp); Af = Zout; ie = 0
      nin = 0; call push_info(inb, nin, info); call push_tdc(inb, nin, Zlb); call push_tdc(inb, nin, Zub)
      call Af_bisection_search(info, Zlb, Zub, Zout, Af, ie)
      nout = 0; call push_tdc(outb, nout, Zout); call push_tdc(outb, nout, Af)
      write(meta, '(A,I0)') 'corr=T;flim=F;ierr=', ie
      call write_row(unit_no, row_cnt, 'TDCS_AFBIS', 'afbis_err1', meta, inb, nin, outb, nout)

      Zlb = mk_tdc(50.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
      Zub = mk_tdc(100.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
      Zout = mk_tdc(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp); Af = Zout; ie = 0
      nin = 0; call push_info(inb, nin, info); call push_tdc(inb, nin, Zlb); call push_tdc(inb, nin, Zub)
      call Af_bisection_search(info, Zlb, Zub, Zout, Af, ie)
      nout = 0; call push_tdc(outb, nout, Zout); call push_tdc(outb, nout, Af)
      write(meta, '(A,I0)') 'corr=T;flim=F;ierr=', ie
      call write_row(unit_no, row_cnt, 'TDCS_AFBIS', 'afbis_err2', meta, inb, nin, outb, nout)

      ! dQdZ_bisection no-root branch (e.g. narrow [-50, -49] where Af>0 on both ends and dQdZ doesn't change sign)
      Zlb = mk_tdc(-50.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
      Zub = mk_tdc(-49.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
      Zout = mk_tdc(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
      has_r = .false.
      nin = 0; call push_info(inb, nin, info); call push_tdc(inb, nin, Zlb); call push_tdc(inb, nin, Zub)
      call dQdZ_bisection_search(info, Zlb, Zub, Zout, has_r)
      nout = 0; call push_tdc(outb, nout, Zout)
      write(meta, '(A,L1)') 'corr=T;flim=F;has_root=', has_r
      call write_row(unit_no, row_cnt, 'TDCS_DQDZ', 'dqdz_noroot', meta, inb, nin, outb, nout)
   end subroutine emit_tdc_support_physics

   subroutine emit_tdc_sol_and_set(unit_no, row_cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: row_cnt
      type(tdc_info) :: info
      type(auto_diff_real_tdc) :: Zlb, Zub
      type(auto_diff_real_star_order1), volatile :: cv, yf, d_out, gt_out
      type(auto_diff_real_star_order1) :: chiT, chiRho, gradr, r_s, P_s, T_s, rho_s, dV, Cp, kap, Hp, gradL, grada, eqw, grav, ener
      real(dp) :: scale_v, r_v, T_v, rho_v, P_v, Cp_v, kap_v, Hp_v, grav_v
      real(dp) :: cv0, alpha, ad, ar, apt, dt_v, m_v, max_cv, ac, as, gr_v
      logical :: corr, flim
      integer :: i, nin, nout
      integer, volatile :: iters, ie, mix_t
      character(len=BUF_LEN) :: inb, outb
      character(len=128) :: cid, meta

      r_v = rsun
      T_v = 1.0e5_dp
      rho_v = 1.0e-5_dp
      P_v = rho_v * T_v * 1.380649e-16_dp / 1.6726219e-24_dp
      Cp_v = 2.0e8_dp
      kap_v = 1.0_dp
      grav_v = standard_cgrav * msun / (r_v * r_v)
      Hp_v = P_v / (rho_v * grav_v)
      m_v = msun
      scale_v = 70.0_dp * lsun * 1.0e-3_dp

      ! Direct get_TDC_solution tests covering positive Y, negative Y (A0<1e-10, Case 1, Case 2, Case 3), report=T, fail
      do i = 1, 9
         Zlb = mk_tdc(-100.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
         Zub = mk_tdc(100.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
         select case (i)
         case (1) ! Y > 0 normal + corr + flim + report
            info = build_tdc_info(r_v, T_v, rho_v, P_v, Cp_v, kap_v, Hp_v, 0.55_dp, 0.4_dp, 0.4_dp, &
               0.0_dp, 0.0_dp, 1.0e12_dp, 1.0e5_dp, 2.0_dp, 1.0_dp, 0.5_dp, 0.25_dp, 1.0_dp, 1.0_dp, 1.0e4_dp, &
               .true., .true., .false.)
            scale_v = info%L%val * 1.0e-3_dp
         case (2) ! Y < 0 with A0 == 0 (<1e-10 radiative exit)
            info = build_tdc_info(r_v, T_v, rho_v, P_v, Cp_v, kap_v, Hp_v, 0.25_dp, 0.4_dp, 0.4_dp, &
               0.0_dp, 0.0_dp, 1.0e12_dp, 0.0_dp, 2.0_dp, 1.0_dp, 0.5_dp, 0.25_dp, 1.0_dp, 1.0_dp, 1.0e4_dp, &
               .true., .false., .false.)
            scale_v = info%L%val * 1.0e-3_dp
         case (3) ! Y < 0 Case 1 (Af(Zlb) == 0 -> quick decay at huge dt)
            info = build_tdc_info(r_v, T_v, rho_v, P_v, Cp_v, kap_v, Hp_v, 0.25_dp, 0.4_dp, 0.4_dp, &
               0.0_dp, 0.0_dp, 1.0e12_dp, 1.0e4_dp, 2.0_dp, 1.0_dp, 0.5_dp, 0.25_dp, 1.0_dp, 1.0_dp, 1.0e12_dp, &
               .false., .false., .false.)
            scale_v = info%L%val * 1.0e-3_dp
         case (4) ! Y < 0 Case 2 (Af(Zub) > 0 -> fast dt, strong positive J2 / negative Y with small Z)
            info = build_tdc_info(r_v, T_v, rho_v, P_v, Cp_v, kap_v, Hp_v, 0.39_dp, 0.4_dp, 0.4_dp, &
               0.0_dp, 0.0_dp, 1.0e12_dp, 1.0e8_dp, 2.0_dp, 1.0_dp, 0.5_dp, 0.25_dp, 1.0_dp, 1.0_dp, 1.0e-4_dp, &
               .false., .false., .false.)
            Zlb = mk_tdc(-30.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
            Zub = mk_tdc(-5.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
            scale_v = info%L%val * 1.0e-3_dp
         case (5) ! Y < 0 Case 3 multi-root / no-root check (dt = 10 s, conv0 = 1e7)
            info = build_tdc_info(r_v, T_v, rho_v, P_v, Cp_v, kap_v, Hp_v, 0.25_dp, 0.4_dp, 0.4_dp, &
               0.0_dp, 0.0_dp, 1.0e12_dp, 1.0e7_dp, 2.0_dp, 1.0_dp, 0.5_dp, 0.25_dp, 1.0_dp, 1.0_dp, 1.0e1_dp, &
               .true., .false., .false.)
            scale_v = info%L%val * 1.0e-3_dp
         case (6) ! Y < 0 Case 3 with gradr close to gradL (0.399) -> hits Case 3 root search!
            info = build_tdc_info(r_v, T_v, rho_v, P_v, Cp_v, kap_v, Hp_v, 0.3999_dp, 0.4_dp, 0.4_dp, &
               0.0_dp, 0.0_dp, 1.0e12_dp, 1.0e7_dp, 2.0_dp, 1.0_dp, 0.5_dp, 0.25_dp, 1.0_dp, 1.0_dp, 1.0e1_dp, &
               .false., .false., .false.)
            scale_v = info%L%val * 1.0e-3_dp
         case (7) ! Y < 0 Case 3 near boundary with dQ/dZ root & Q(Y1)>0
            info = build_tdc_info(r_v, T_v, rho_v, P_v, Cp_v, kap_v, Hp_v, 0.399999_dp, 0.4_dp, 0.4_dp, &
               0.0_dp, 0.0_dp, 1.0e12_dp, 1.0e8_dp, 2.0_dp, 1.0_dp, 0.5_dp, 0.25_dp, 1.0_dp, 1.0_dp, 1.0e2_dp, &
               .true., .false., .false.)
            scale_v = info%L%val * 1.0e-3_dp
         case (8) ! Y > 0 with narrow invalid bracket -> ierr = 1 inside bracket_plus_Newton
            info = build_tdc_info(r_v, T_v, rho_v, P_v, Cp_v, kap_v, Hp_v, 0.55_dp, 0.4_dp, 0.4_dp, &
               0.0_dp, 0.0_dp, 1.0e12_dp, 1.0e5_dp, 2.0_dp, 1.0_dp, 0.5_dp, 0.25_dp, 1.0_dp, 1.0_dp, 1.0e4_dp, &
               .false., .false., .false.)
            Zlb = mk_tdc(-100.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
            Zub = mk_tdc(-90.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
            scale_v = info%L%val * 1.0e-3_dp
         case default ! Y > 0 with non-zero Eq_div_w, TDC_alpha_R, TDC_alpha_Pt, dV
            info = build_tdc_info(r_v, T_v, rho_v, P_v, Cp_v, kap_v, Hp_v, 0.70_dp, 0.4_dp, 0.4_dp, &
               5.0e-2_dp, 0.05_dp, 1.0e12_dp, 1.0e4_dp, 1.8_dp, 1.2_dp, 0.8_dp, 0.5_dp, 0.9_dp, 1.1_dp, 5.0e3_dp, &
               .false., .true., .false.)
            scale_v = info%L%val * 1.0e-3_dp
         end select
         cv = mk_star(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
         yf = mk_star(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
         iters = 0; ie = 0
         call get_TDC_solution(info, scale_v, Zlb, Zub, cv, yf, iters, ie)
         nin = 0; nout = 0
         call push_info(inb, nin, info); call push_hex(inb, nin, scale_v)
         call push_tdc(inb, nin, Zlb); call push_tdc(inb, nin, Zub)
         call push_star(outb, nout, cv); call push_star(outb, nout, yf)
         write(cid, '(A,I0)') 'tdcsol_', i
         write(meta, '(A,L1,A,L1,A,I0,A,I0)') 'corr=', info%include_mlt_corr_to_TDC, &
            ';flim=', info%use_TDC_enthalpy_flux_limiter, ';iters=', iters, ';ierr=', ie
         call write_row(unit_no, row_cnt, 'TDC_SOL', cid, meta, inb, nin, outb, nout)
      end do

      ! Wide set_TDC grid (corr T/F, flim T/F, max_conv_vel active T/F, negative Y, Eq_div_w/TDC_alpha_R/Pt, edge values)
      do i = 1, 14
         cv0 = 1.0e5_dp; alpha = 2.0_dp; ad = 1.0_dp; ar = 0.0_dp; apt = 0.0_dp; ac = 1.0_dp; as = 1.0_dp
         dt_v = 1.0e4_dp; max_cv = 1.0e99_dp; corr = .true.; flim = .false.; gr_v = 0.55_dp
         T_v = 1.0e5_dp; rho_v = 1.0e-5_dp; kap_v = 1.0_dp; Cp_v = 2.0e8_dp
         P_v = rho_v * T_v * 1.380649e-16_dp / 1.6726219e-24_dp
         Hp_v = P_v / (rho_v * grav_v)
         dV = mk_star(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         eqw = mk_star(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         ener = mk_star(1.0e12_dp, 1.0e10_dp, -1.0e10_dp, 0.0_dp, 1.0e9_dp, neg_zero)

         select case (i)
         case (1); corr = .false.; flim = .false.
         case (2); corr = .true.;  flim = .false.
         case (3); corr = .false.; flim = .true.;  gr_v = 0.90_dp
         case (4); corr = .true.;  flim = .true.;  gr_v = 1.50_dp
         case (5); corr = .false.; max_cv = 1.0e3_dp ! active max_conv_vel cap (corr=F)
         case (6); corr = .true.;  max_cv = 1.0e3_dp ! active max_conv_vel cap (corr=T)
         case (7); ar = 1.0_dp; apt = 1.0_dp; dV = mk_star(1.0e-2_dp, 1.0e-4_dp, -2.0e-4_dp, 0.0_dp, 0.0_dp, neg_zero)
                   eqw = mk_star(0.02_dp, 0.01_dp, -0.01_dp, 0.005_dp, 0.0_dp, neg_zero); flim = .true.
         case (8); gr_v = 0.25_dp; cv0 = 0.0_dp ! radiative exact
         case (9); gr_v = 0.3999_dp; cv0 = 1.0e7_dp; dt_v = 1.0e1_dp ! negative-Y root
         case (10); gr_v = 0.399999_dp; cv0 = 1.0e8_dp; dt_v = 1.0e2_dp; flim = .true. ! negative-Y near root
         case (11); gr_v = 0.55_dp; ar = 2.0_dp; apt = 1.5_dp; dV = mk_star(-1.0e-2_dp, -1.0e-4_dp, 2.0e-4_dp, 0.0_dp, 0.0_dp, neg_zero)
         case (12); T_v = 3.0e6_dp; rho_v = 1.0e-2_dp; kap_v = 0.35_dp ! interior envelope
                    P_v = rho_v * T_v * 1.380649e-16_dp / 1.6726219e-24_dp; Hp_v = P_v / (rho_v * grav_v); gr_v = 0.42_dp
         case (13); gr_v = neg_zero ! -0.0 gradient
         case (14); gr_v = qnan; cv0 = 0.0_dp ! NaN gradr -> check radiative branch (L%val <= L0%val is false? wait!)
                    ! Wait: for gr_v = NaN, Y_is_positive = (Q0 > 0) -> NaN > 0 is FALSE -> Y < 0 -> L/L0? Let's test!
         end select

         chiT   = mk_star(1.0_dp, 0.01_dp, -0.02_dp, 0.0_dp, 0.03_dp, neg_zero)
         chiRho = mk_star(1.0_dp, -0.01_dp, 0.02_dp, 0.0_dp, -0.03_dp, neg_zero)
         gradr  = mk_star(gr_v, 0.4_dp, -0.2_dp, 0.1_dp, 0.05_dp, neg_zero)
         r_s    = mk_star(r_v, 0.1_dp * r_v, 0.0_dp, -0.05_dp * r_v, 0.0_dp, neg_zero)
         P_s    = mk_star(P_v, 0.15_dp * P_v, -0.25_dp * P_v, 0.0_dp, 0.0_dp, neg_zero)
         T_s    = mk_star(T_v, 0.2_dp * T_v, 0.1_dp * T_v, 0.0_dp, -0.02_dp * T_v, neg_zero)
         rho_s  = mk_star(rho_v, -0.1_dp * rho_v, 0.3_dp * rho_v, 0.0_dp, 0.01_dp * rho_v, neg_zero)
         Cp     = mk_star(Cp_v, 0.05_dp * Cp_v, 0.0_dp, 0.1_dp * Cp_v, -0.03_dp * Cp_v, neg_zero)
         kap    = mk_star(kap_v, -0.07_dp * kap_v, 0.02_dp * kap_v, 0.0_dp, 0.04_dp * kap_v, neg_zero)
         Hp     = mk_star(Hp_v, 0.03_dp * Hp_v, -0.01_dp * Hp_v, 0.02_dp * Hp_v, 0.0_dp, neg_zero)
         gradL  = mk_star(0.4_dp, 0.0_dp, 0.25_dp, -0.15_dp, 0.08_dp, neg_zero)
         grada  = mk_star(0.4_dp, -0.1_dp, 0.3_dp, 0.0_dp, 0.02_dp, neg_zero)
         grav   = mk_star(grav_v, 1.0e-5_dp * grav_v, -2.0e-5_dp * grav_v, 0.0_dp, 3.0e-6_dp * grav_v, neg_zero)
         scale_v = 64.0_dp * pi * boltz_sigma * (T_v**4) * grav_v * (r_v**2) * 0.4_dp / (3.0_dp * P_v * kap_v)
         if (scale_v <= 0.0_dp .or. .not. (scale_v == scale_v)) scale_v = 1.0e34_dp

         mix_t = no_mixing; iters = 0; ie = 0
         cv = mk_star(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
         d_out = cv; yf = gradr - gradL; gt_out = gradr
         call set_TDC(cv0, alpha, ad, ar, apt, dt_v, standard_cgrav, m_v, .false., &
            mix_t, scale_v, chiT, chiRho, gradr, r_s, P_s, T_s, rho_s, dV, Cp, kap, &
            Hp, gradL, grada, cv, d_out, yf, gt_out, iters, max_cv, eqw, grav, corr, ac, as, flim, ener, ie)

         nin = 0; nout = 0
         call push_hex(inb, nin, cv0); call push_hex(inb, nin, alpha); call push_hex(inb, nin, ad)
         call push_hex(inb, nin, ar); call push_hex(inb, nin, apt); call push_hex(inb, nin, dt_v)
         call push_hex(inb, nin, standard_cgrav); call push_hex(inb, nin, m_v); call push_hex(inb, nin, scale_v)
         call push_hex(inb, nin, max_cv); call push_hex(inb, nin, ac); call push_hex(inb, nin, as)
         call push_star(inb, nin, chiT); call push_star(inb, nin, chiRho); call push_star(inb, nin, gradr)
         call push_star(inb, nin, r_s); call push_star(inb, nin, P_s); call push_star(inb, nin, T_s)
         call push_star(inb, nin, rho_s); call push_star(inb, nin, dV); call push_star(inb, nin, Cp)
         call push_star(inb, nin, kap); call push_star(inb, nin, Hp); call push_star(inb, nin, gradL)
         call push_star(inb, nin, grada); call push_star(inb, nin, eqw); call push_star(inb, nin, grav)
         call push_star(inb, nin, ener)
         call push_star(outb, nout, cv); call push_star(outb, nout, d_out)
         call push_star(outb, nout, yf); call push_star(outb, nout, gt_out)
         write(cid, '(A,I0)') 'tdcset_', i
         write(meta, '(A,L1,A,L1,A,I0,A,I0,A,I0)') 'corr=', corr, ';flim=', flim, ';mix=', mix_t, ';iters=', iters, ';ierr=', ie
         call write_row(unit_no, row_cnt, 'TDC_SET', cid, meta, inb, nin, outb, nout)
      end do
   end subroutine emit_tdc_sol_and_set

   subroutine emit_mlt(unit_no, row_cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: row_cnt
      character(len=16) :: opts(9)
      type(auto_diff_real_star_order1) :: chiT, chiRho, Cp, grav, Lambda, rho, P, T, kap, gradr, grada, gradL
      type(auto_diff_real_star_order1), volatile :: Gamma, gradT, Y_face, conv_vel, D
      real(dp) :: alpha, nu, y, max_cv, grav_v, P_v, Hp_v
      integer :: i, j, nin, nout, mkind
      integer, volatile :: mix_t, ie
      character(len=BUF_LEN) :: inb, outb
      character(len=128) :: cid, meta, kind_s

      opts(1) = 'Cox'
      opts(2) = 'TDC'
      opts(3) = 'Henyey'
      opts(4) = 'ML1'
      opts(5) = 'ML2'
      opts(6) = 'Mihalas'
      opts(7) = 'Cox   '
      opts(8) = 'Henyey  '
      opts(9) = 'Unknown' ! ONLY used with gradr <= gradl (safe radiative branch!)

      grav_v = standard_cgrav * msun / (rsun * rsun)
      P_v = 1.0e-5_dp * 1.0e5_dp * 1.380649e-16_dp / 1.6726219e-24_dp
      Hp_v = P_v / (1.0e-5_dp * grav_v)

      ! Sweep all 8 valid options x 6 physical regimes + 3 early exits + IEEE edges via set_MLT & calc_MLT
      do i = 1, 8
         do j = 1, 7
            alpha = 2.0_dp; nu = 8.0_dp; y = 1.0_dp / 3.0_dp; max_cv = 1.0e99_dp
            chiT   = mk_star(1.0_dp, 0.01_dp, -0.02_dp, 0.0_dp, 0.03_dp, neg_zero)
            chiRho = mk_star(1.0_dp, -0.01_dp, 0.02_dp, 0.0_dp, -0.03_dp, neg_zero)
            Cp     = mk_star(2.0e8_dp, 1.0e6_dp, -2.0e6_dp, 0.0_dp, 5.0e5_dp, neg_zero)
            grav   = mk_star(grav_v, 1.0_dp, -2.0_dp, 0.0_dp, 0.5_dp, neg_zero)
            Lambda = mk_star(2.0_dp * Hp_v, 1.0e5_dp, -2.0e5_dp, 0.0_dp, 0.5e5_dp, neg_zero)
            rho    = mk_star(1.0e-5_dp, -1.0e-7_dp, 2.0e-7_dp, 0.0_dp, 5.0e-8_dp, neg_zero)
            P      = mk_star(P_v, 1.0e-2_dp * P_v, -2.0e-2_dp * P_v, 0.0_dp, 0.0_dp, neg_zero)
            T      = mk_star(1.0e5_dp, 1.0e3_dp, -2.0e3_dp, 0.0_dp, 5.0e2_dp, neg_zero)
            kap    = mk_star(1.0_dp, -0.05_dp, 0.02_dp, 0.0_dp, 0.01_dp, neg_zero)
            grada  = mk_star(0.4_dp, -0.1_dp, 0.2_dp, 0.0_dp, 0.05_dp, neg_zero)
            gradL  = mk_star(0.4_dp, 0.0_dp, 0.15_dp, -0.05_dp, 0.02_dp, neg_zero)
            gradr  = mk_star(0.55_dp, 0.3_dp, -0.2_dp, 0.1_dp, 0.05_dp, neg_zero)

            select case (j)
            case (1) ! Standard convective
            case (2) ! Optically thin (low rho/kap) -> triggers f0_sq <= 0 or thin Henyey/Mihalas
               rho = mk_star(1.0e-12_dp, -1.0e-14_dp, 2.0e-14_dp, 0.0_dp, 0.0_dp, neg_zero)
               kap = mk_star(1.0e-4_dp, -1.0e-6_dp, 2.0e-6_dp, 0.0_dp, 0.0_dp, neg_zero)
            case (3) ! Highly efficient (Zeta >= 1 clamp -> NoMixing if Y_face <= 0)
               T = mk_star(1.0e6_dp, 1.0e4_dp, -2.0e4_dp, 0.0_dp, 0.0_dp, neg_zero)
               rho = mk_star(1.0e1_dp, -0.1_dp, 0.2_dp, 0.0_dp, 0.0_dp, neg_zero)
               P = mk_star(1.0e15_dp, 1.0e12_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
               kap = mk_star(1.0e4_dp, 10.0_dp, -10.0_dp, 0.0_dp, 0.0_dp, neg_zero)
               Lambda = mk_star(1.0e9_dp, 1.0e6_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            case (4) ! Radiative (gradr == gradL)
               gradr = mk_star(0.4_dp, 0.1_dp, -0.2_dp, 0.0_dp, 0.05_dp, neg_zero)
            case (5) ! Active max_conv_vel cap (conv_vel%val = max_conv_vel, preserving partials!)
               max_cv = 1.0e3_dp
            case (6) ! Negative/small delta or early exit (Lambda = 0 -> Zeta -> NaN/Inf check)
               Lambda = mk_star(pos_zero, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            case (7) ! Huge gradr & small omega -> tests f0_sq <= 0 trig path
               gradr = mk_star(1.0e10_dp, 1.0e8_dp, -2.0e8_dp, 0.0_dp, 0.0_dp, neg_zero)
               rho = mk_star(1.0e-9_dp, 1.0e-11_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
               kap = mk_star(1.0e-2_dp, 1.0e-4_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
               nu = 2.0_dp; y = 0.5_dp
            end select

            do mkind = 1, 2
               ! Canonical caller baseline (matches turb_support.f90:282-288)
               Gamma = mk_star(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
               gradT = gradr
               Y_face = gradr - gradL
               conv_vel = Gamma
               D = Gamma
               mix_t = no_mixing
               ie = 0
               if (mkind == 1) then
                  call set_MLT(opts(i), alpha, nu, y, chiT, chiRho, Cp, grav, Lambda, rho, P, T, kap, &
                     gradr, grada, gradL, Gamma, gradT, Y_face, conv_vel, D, mix_t, max_cv, ie)
                  kind_s = 'MLT_SET'
               else
                  call calc_MLT(opts(i), alpha, nu, y, chiT, chiRho, Cp, grav, Lambda, rho, P, T, kap, &
                     gradr, grada, gradL, Gamma, gradT, Y_face, conv_vel, D, mix_t, max_cv, ie)
                  kind_s = 'MLT_CALC'
               end if
               nin = 0; nout = 0
               call push_hex(inb, nin, alpha); call push_hex(inb, nin, nu); call push_hex(inb, nin, y); call push_hex(inb, nin, max_cv)
               call push_star(inb, nin, chiT); call push_star(inb, nin, chiRho); call push_star(inb, nin, Cp)
               call push_star(inb, nin, grav); call push_star(inb, nin, Lambda); call push_star(inb, nin, rho)
               call push_star(inb, nin, P); call push_star(inb, nin, T); call push_star(inb, nin, kap)
               call push_star(inb, nin, gradr); call push_star(inb, nin, grada); call push_star(inb, nin, gradL)
               call push_star(outb, nout, Gamma); call push_star(outb, nout, gradT)
               call push_star(outb, nout, Y_face); call push_star(outb, nout, conv_vel); call push_star(outb, nout, D)
               write(cid, '(A,I0,A,I0)') 'mlt_', i, '_', j
               if (i == 7) then
                  write(meta, '(A,I0,A,I0)') 'opt=[Cox   ];mix=', mix_t, ';ierr=', ie
               else if (i == 8) then
                  write(meta, '(A,I0,A,I0)') 'opt=[Henyey  ];mix=', mix_t, ';ierr=', ie
               else
                  write(meta, '(A,A,A,I0,A,I0)') 'opt=[', trim(opts(i)), '];mix=', mix_t, ';ierr=', ie
               end if
               call write_row(unit_no, row_cnt, kind_s, cid, meta, inb, nin, outb, nout)
            end do
         end do
      end do

      ! Edge values: gradr in {neg_zero, -Inf, +Inf, qnan, pay_nan}, subnormal Cp/rho, Unknown opt on radiative
      do j = 1, 7
         alpha = 2.0_dp; nu = 8.0_dp; y = 1.0_dp / 3.0_dp; max_cv = 1.0e99_dp
         chiT   = mk_star(1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         chiRho = mk_star(1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         Cp     = mk_star(2.0e8_dp, 1.0e6_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         grav   = mk_star(grav_v, 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         Lambda = mk_star(Hp_v, 1.0e5_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         rho    = mk_star(1.0e-5_dp, -1.0e-7_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         P      = mk_star(P_v, 1.0e-2_dp * P_v, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         T      = mk_star(1.0e5_dp, 1.0e3_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         kap    = mk_star(1.0_dp, -0.05_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         grada  = mk_star(0.4_dp, -0.1_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         gradL  = mk_star(0.4_dp, 0.1_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         i = 1
         select case (j)
         case (1); gradr = mk_star(neg_zero, -0.5_dp, 0.5_dp, 0.0_dp, 0.0_dp, neg_zero); gradL = mk_star(pos_zero, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         case (2); gradr = mk_star(neg_inf, 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         case (3); gradr = mk_star(pos_inf, 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         case (4); gradr = mk_star(pay_nan, 1.0_dp, -2.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         case (5); gradr = mk_star(0.6_dp, 0.1_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero); Cp = mk_star(pos_sub, 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         case (6); gradr = mk_star(0.6_dp, 0.1_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero); T = mk_star(pos_tiny, 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         case (7); i = 9; gradr = mk_star(0.3_dp, 0.1_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         end select
         Gamma = mk_star(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
         gradT = gradr; Y_face = gradr - gradL; conv_vel = Gamma; D = Gamma; mix_t = no_mixing; ie = 0
         call set_MLT(opts(i), alpha, nu, y, chiT, chiRho, Cp, grav, Lambda, rho, P, T, kap, &
            gradr, grada, gradL, Gamma, gradT, Y_face, conv_vel, D, mix_t, max_cv, ie)
         nin = 0; nout = 0
         call push_hex(inb, nin, alpha); call push_hex(inb, nin, nu); call push_hex(inb, nin, y); call push_hex(inb, nin, max_cv)
         call push_star(inb, nin, chiT); call push_star(inb, nin, chiRho); call push_star(inb, nin, Cp)
         call push_star(inb, nin, grav); call push_star(inb, nin, Lambda); call push_star(inb, nin, rho)
         call push_star(inb, nin, P); call push_star(inb, nin, T); call push_star(inb, nin, kap)
         call push_star(inb, nin, gradr); call push_star(inb, nin, grada); call push_star(inb, nin, gradL)
         call push_star(outb, nout, Gamma); call push_star(outb, nout, gradT)
         call push_star(outb, nout, Y_face); call push_star(outb, nout, conv_vel); call push_star(outb, nout, D)
         write(cid, '(A,I0)') 'mlt_edge_', j
         write(meta, '(A,A,A,I0,A,I0)') 'opt=[', trim(opts(i)), '];mix=', mix_t, ';ierr=', ie
         call write_row(unit_no, row_cnt, 'MLT_SET', cid, meta, inb, nin, outb, nout)
      end do
   end subroutine emit_mlt

   subroutine emit_semiconvection(unit_no, row_cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: row_cnt
      character(len=36) :: opts(5)
      type(auto_diff_real_star_order1) :: L, Lambda, T, P, Pr, beta, kap, rho, Cp, gradr, grada, gradL
      type(auto_diff_real_star_order1), volatile :: gradT, Y_face, conv_vel, D
      real(dp) :: alpha_sc, gradL_comp, m_v
      integer :: i, j, mkind, nin, nout
      integer, volatile :: mix_t, ie
      character(len=BUF_LEN) :: inb, outb
      character(len=128) :: cid, meta, kind_s

      opts(1) = 'Langer_85 mixing; gradT = gradr'
      opts(2) = 'Langer_85'
      opts(3) = 'Langer_85   '
      opts(4) = 'Langer_85 mixing; gradT = gradr  '
      opts(5) = 'Unknown_SC'

      do i = 1, 5
         do j = 1, 8
            if (i >= 3 .and. j > 2) cycle
            alpha_sc = 0.04_dp; gradL_comp = 0.05_dp; m_v = msun
            L     = mk_star(1.0e2_dp * lsun, 1.0_dp * lsun, -2.0_dp * lsun, 0.0_dp, 0.5_dp * lsun, neg_zero)
            Lambda = mk_star(1.0e9_dp, 1.0e6_dp, -2.0e6_dp, 0.0_dp, 0.0_dp, neg_zero)
            T     = mk_star(1.0e7_dp, 1.0e5_dp, -2.0e5_dp, 0.0_dp, 1.0e4_dp, neg_zero)
            P     = mk_star(1.0e17_dp, 1.0e15_dp, -1.0e15_dp, 0.0_dp, 0.0_dp, neg_zero)
            Pr    = mk_star(1.0e16_dp, 1.0e14_dp, -1.0e14_dp, 0.0_dp, 0.0_dp, neg_zero)
            beta  = mk_star(0.9_dp, -0.05_dp, 0.02_dp, 0.0_dp, 0.01_dp, neg_zero)
            kap   = mk_star(0.5_dp, 0.01_dp, -0.02_dp, 0.0_dp, 0.0_dp, neg_zero)
            rho   = mk_star(1.0e1_dp, -0.1_dp, 0.2_dp, 0.0_dp, 0.05_dp, neg_zero)
            Cp    = mk_star(3.0e8_dp, 1.0e6_dp, -2.0e6_dp, 0.0_dp, 0.0_dp, neg_zero)
            grada = mk_star(0.40_dp, 0.01_dp, -0.02_dp, 0.0_dp, 0.005_dp, neg_zero)
            gradL = mk_star(0.45_dp, 0.02_dp, -0.01_dp, 0.0_dp, 0.005_dp, neg_zero)
            gradr = mk_star(0.42_dp, 0.05_dp, -0.03_dp, 0.0_dp, 0.01_dp, neg_zero)

            select case (j)
            case (1) ! Active semiconvection (0 < alpha < 1)
            case (2) ! alpha > 1 clamp (min(1d0, alpha_sc))
               alpha_sc = 2.5_dp
            case (3) ! D <= 0 early exit (gradr < grada)
               gradr = mk_star(0.35_dp, 0.05_dp, -0.03_dp, 0.0_dp, 0.0_dp, neg_zero)
            case (4) ! D == -0.0 early exit (gradr == grada)
               gradr = mk_star(0.40_dp, 0.05_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            case (5) ! D == NaN (gradr == gradL -> (gradr-grada)/(0) = +Inf, or gradr=qnan -> NaN!)
               gradr = mk_star(qnan, 0.05_dp, -0.03_dp, 0.0_dp, 0.0_dp, neg_zero)
            case (6) ! alpha_sc == NaN -> test minsd(1.0, alpha_sc) NaN behavior!
               alpha_sc = pay_nan
            case (7) ! Infinity beta / huge L -> test dual real promotion & 0*Inf
               beta = mk_star(pos_inf, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            case (8) ! Subnormal / tiny
               T = mk_star(pos_tiny, 1.0_dp, -1.0_dp, 0.0_dp, 0.0_dp, neg_zero)
            end select

            do mkind = 1, 2
               ! Initialize caller baseline to zero/no_mixing cleanly
               gradT = mk_star(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
               Y_face = gradT; conv_vel = gradT; D = gradT; mix_t = no_mixing; ie = 0
               if (mkind == 1) then
                  call set_semiconvection(L, Lambda, m_v, T, P, Pr, beta, kap, rho, alpha_sc, &
                     opts(i), standard_cgrav, Cp, gradr, grada, gradL, gradL_comp, &
                     gradT, Y_face, conv_vel, D, mix_t, ie)
                  kind_s = 'SC_SET'
               else
                  call calc_semiconvection(L, Lambda, m_v, T, P, Pr, beta, kap, rho, alpha_sc, &
                     opts(i), standard_cgrav, Cp, gradr, grada, gradL, gradL_comp, &
                     gradT, Y_face, conv_vel, D, mix_t, ie)
                  kind_s = 'SC_CALC'
               end if
               nin = 0; nout = 0
               call push_hex(inb, nin, alpha_sc); call push_hex(inb, nin, standard_cgrav)
               call push_hex(inb, nin, gradL_comp); call push_hex(inb, nin, m_v)
               call push_star(inb, nin, L); call push_star(inb, nin, Lambda); call push_star(inb, nin, T)
               call push_star(inb, nin, P); call push_star(inb, nin, Pr); call push_star(inb, nin, beta)
               call push_star(inb, nin, kap); call push_star(inb, nin, rho); call push_star(inb, nin, Cp)
               call push_star(inb, nin, gradr); call push_star(inb, nin, grada); call push_star(inb, nin, gradL)
               call push_star(outb, nout, gradT); call push_star(outb, nout, Y_face)
               call push_star(outb, nout, conv_vel); call push_star(outb, nout, D)
               write(cid, '(A,I0,A,I0)') 'sc_', i, '_', j
               if (i == 3) then
                  write(meta, '(A,I0,A,I0)') 'opt=[Langer_85   ];mix=', mix_t, ';ierr=', ie
               else if (i == 4) then
                  write(meta, '(A,I0,A,I0)') 'opt=[Langer_85 mixing; gradT = gradr  ];mix=', mix_t, ';ierr=', ie
               else
                  write(meta, '(A,A,A,I0,A,I0)') 'opt=[', trim(opts(i)), '];mix=', mix_t, ';ierr=', ie
               end if
               call write_row(unit_no, row_cnt, kind_s, cid, meta, inb, nin, outb, nout)
            end do
         end do
      end do
   end subroutine emit_semiconvection

   subroutine emit_thermohaline(unit_no, row_cnt)
      integer, intent(in) :: unit_no
      integer, intent(inout) :: row_cnt
      character(len=32) :: opts(6), isonames(5)
      real(dp) :: grada_v, gradr_v, T_v, kap_v, rho_v, Cp_v, glc_v, xh1_v, thc_v, lam_v
      real(dp), volatile :: d_thrm
      type(auto_diff_real_star_order1) :: lam_s, grada_s, gradr_s, T_s, kap_s, rho_s, Cp_s
      type(auto_diff_real_star_order1), volatile :: D_s, gt_s, yf_s, cv_s
      integer :: i, j, k, iso, nin, nout
      integer, volatile :: mix_t, ie
      character(len=BUF_LEN) :: inb, outb
      character(len=128) :: cid, meta

      opts(1) = 'Kippenhahn'
      opts(2) = 'Traxler_Garaud_Stellmach_11'
      opts(3) = 'Brown_Garaud_Stellmach_13'
      opts(4) = 'Kippenhahn  '
      opts(5) = 'Brown_Garaud_Stellmach_13 '
      opts(6) = 'Unknown_TH'
      isonames = (/ 'he3 ', 'he4 ', 'c12 ', 'o16 ', 'n14 ' /)

      ! Wide get_D_thermohaline grid hitting Kippenhahn, TGS11, BGS13 (r_th>=1, 0.5<=r_th<1, r_th<0.5 with r_th>Pr and r_th<=Pr, r_th<=0, NR retry/fallback, XH1=0 chemZ<=2)
      do i = 1, 6
         do j = 1, 18
            if (i /= 3 .and. j > 5) cycle
            if (i >= 4 .and. j > 2) cycle
            grada_v = 0.40_dp; gradr_v = 0.25_dp; T_v = 5.0e6_dp; kap_v = 0.5_dp
            rho_v = 10.0_dp; Cp_v = 3.0e8_dp; glc_v = -0.10_dp; xh1_v = 0.70_dp; thc_v = 2.0_dp
            k = 1
            select case (j)
            case (1) ! Moderate regime (r_th ~ 0.1-0.4 < 0.5)
            case (2) ! XH1 = 0 -> chemZ <= 2 branch in get_diff_coeffs, driving iso c12
               xh1_v = 0.0_dp; k = 3
            case (3) ! 0.5 <= r_th < 1 (BGS13 asymptotic maxl2, analytical_estimate r_th>=0.5)
               glc_v = -0.02_dp; T_v = 2.0e7_dp; rho_v = 1.0_dp; k = 2
            case (4) ! r_th >= 1 (D_thrm = 0 in TGS11 and BGS13)
               gradr_v = 0.3999_dp; glc_v = -1.0e-6_dp; T_v = 1.0e6_dp; rho_v = 1.0e3_dp; k = 4
            case (5) ! r_th <= 0 (R0 < 1) -> TGS11/BGS13 fallback
               gradr_v = 0.35_dp; glc_v = -0.5_dp; thc_v = 1.0_dp
            case (6) ! BGS13 r_th < 0.5 and r_th > prandtl (B14 guess)
               T_v = 1.0e8_dp; rho_v = 1.0_dp; kap_v = 0.2_dp; gradr_v = 0.30_dp; glc_v = -0.01_dp; k = 1
            case (7) ! BGS13 r_th < 0.5 and r_th <= prandtl (B5 guess)
               T_v = 5.0e5_dp; rho_v = 1.0e2_dp; kap_v = 5.0_dp; gradr_v = 0.399_dp; glc_v = -0.05_dp; k = 3
            case (8) ! BGS13 very small tau/pr regime forcing NR retries/fallback
               T_v = 2.0e5_dp; rho_v = 1.0e3_dp; kap_v = 20.0_dp; gradr_v = 0.39_dp; glc_v = -0.005_dp; xh1_v = 0.0_dp; k = 4
            case (9) ! High Pr regime where analytical_estimate_th lambdamax < 0 clamp triggers!
               T_v = 1.0e4_dp; rho_v = 1.0e4_dp; kap_v = 100.0_dp; gradr_v = 0.38_dp; glc_v = -0.1_dp; xh1_v = 0.0_dp; k = 2
            case (10) ! grada - gradr <= 0 -> dgrad clamped to 1e-40 (maxsd)
               gradr_v = 0.45_dp
            case (11) ! grada = qnan -> tests (grada - gradr) max(1e-40, NaN) without dgesvx if Kippenhahn!
               if (i == 1) then
                  grada_v = pay_nan
               else
                  T_v = 3.0e6_dp; rho_v = 0.05_dp; kap_v = 1.0_dp; gradr_v = 0.35_dp; glc_v = -0.02_dp
               end if
            case (12) ! XH1 tiny below 1e-10 vs just above 1e-10
               xh1_v = 2.0e-10_dp; gradr_v = 0.30_dp; glc_v = -0.05_dp; k = 2
            case (13) ! -0.0 & subnormal test
               xh1_v = neg_zero; glc_v = -0.05_dp; T_v = 1.0e7_dp; rho_v = 5.0_dp
            case (14) ! Edge huge/tiny for Kippenhahn & BGS13 normal
               T_v = 5.0e7_dp; rho_v = 0.01_dp; kap_v = 0.4_dp; gradr_v = 0.1_dp; glc_v = -0.2_dp; thc_v = 3.5_dp
            case (15) ! BGS13 chemZ > 2 (c12), D > 0: kmu denominator ((sqrt5*rho)*chemZ)*chemZ (thermohaline.f90:133)
               T_v = 2.0e7_dp; glc_v = -0.02_dp; k = 3
            case (16) ! BGS13 chemZ > 2 (c12), D > 0, low T
               T_v = 1.0e6_dp; k = 3
            case (17) ! BGS13 chemZ > 2 (c12), D > 0, XH1 = 0
               T_v = 2.0e7_dp; rho_v = 5.0_dp; glc_v = -0.02_dp; xh1_v = 0.0_dp; k = 3
            case (18) ! BGS13 chemZ > 2 (n14), D > 0
               rho_v = 100.0_dp; xh1_v = 0.3_dp; k = 5
            end select

            iso = chem_get_iso_id(trim(isonames(k)))
            if (iso <= 0) stop 'chem_get_iso_id failed'
            d_thrm = 0.0_dp; ie = 0
            call get_D_thermohaline(opts(i), grada_v, gradr_v, T_v, kap_v, rho_v, Cp_v, glc_v, &
               iso, xh1_v, thc_v, d_thrm, ie)
            nin = 0; nout = 0
            call push_hex(inb, nin, grada_v); call push_hex(inb, nin, gradr_v); call push_hex(inb, nin, T_v)
            call push_hex(inb, nin, kap_v); call push_hex(inb, nin, rho_v); call push_hex(inb, nin, Cp_v)
            call push_hex(inb, nin, glc_v); call push_hex(inb, nin, xh1_v); call push_hex(inb, nin, thc_v)
            call push_hex(outb, nout, d_thrm)
            write(cid, '(A,I0,A,I0)') 'thrmd_', i, '_', j
            if (i == 4) then
               write(meta, '(A,I0,A,I0,A,I0)') 'opt=[Kippenhahn  ];z=', chem_isos%Z(iso), ';a=', chem_isos%Z_plus_N(iso), ';ierr=', ie
            else if (i == 5) then
               write(meta, '(A,I0,A,I0,A,I0)') 'opt=[Brown_Garaud_Stellmach_13 ];z=', chem_isos%Z(iso), ';a=', chem_isos%Z_plus_N(iso), ';ierr=', ie
            else
               write(meta, '(A,A,A,I0,A,I0,A,I0)') 'opt=[', trim(opts(i)), '];z=', chem_isos%Z(iso), ';a=', chem_isos%Z_plus_N(iso), ';ierr=', ie
            end if
            call write_row(unit_no, row_cnt, 'THRM_GETD', cid, meta, inb, nin, outb, nout)
         end do
      end do

      ! set_thermohaline DualOrder1<33> cases (incl Kippenhahn NaN/Inf check + BGS13)
      do i = 1, 6
         grada_v = 0.40_dp; gradr_v = 0.25_dp; T_v = 5.0e6_dp; kap_v = 0.5_dp
         rho_v = 10.0_dp; Cp_v = 3.0e8_dp; glc_v = -0.10_dp; xh1_v = 0.70_dp; thc_v = 2.0_dp; lam_v = 1.0e9_dp
         j = 1
         select case (i)
         case (1); j = 1
         case (2); j = 2
         case (3); j = 3
         case (4); j = 1; kap_v = pos_zero ! D = Inf -> tests 3*D with DualOrder1 Inf*0!
         case (5); j = 1; grada_v = pay_nan ! tests max(1e-40, NaN) in set_thermohaline!
         case (6); j = 6; gradr_v = 0.30_dp ! unknown option
         end select
         iso = chem_get_iso_id('he3')
         lam_s   = mk_star(lam_v, 1.0e5_dp, -2.0e5_dp, 0.0_dp, 0.5e5_dp, neg_zero)
         grada_s = mk_star(grada_v, 0.1_dp, -0.2_dp, 0.0_dp, 0.05_dp, neg_zero)
         gradr_s = mk_star(gradr_v, -0.3_dp, 0.1_dp, 0.0_dp, 0.02_dp, neg_zero)
         T_s     = mk_star(T_v, 1.0e3_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         kap_s   = mk_star(kap_v, 0.01_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         rho_s   = mk_star(rho_v, -0.1_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         Cp_s    = mk_star(Cp_v, 1.0e5_dp, 0.0_dp, 0.0_dp, 0.0_dp, neg_zero)
         D_s = mk_star(0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp)
         gt_s = D_s; yf_s = D_s; cv_s = D_s; mix_t = no_mixing; ie = 0
         call set_thermohaline(opts(j), lam_s, grada_s, gradr_s, T_s, kap_s, rho_s, Cp_s, glc_v, &
            iso, xh1_v, thc_v, D_s, gt_s, yf_s, cv_s, mix_t, ie)
         nin = 0; nout = 0
         call push_hex(inb, nin, glc_v); call push_hex(inb, nin, xh1_v); call push_hex(inb, nin, thc_v)
         call push_star(inb, nin, lam_s); call push_star(inb, nin, grada_s); call push_star(inb, nin, gradr_s)
         call push_star(inb, nin, T_s); call push_star(inb, nin, kap_s); call push_star(inb, nin, rho_s)
         call push_star(inb, nin, Cp_s)
         call push_star(outb, nout, D_s); call push_star(outb, nout, gt_s)
         call push_star(outb, nout, yf_s); call push_star(outb, nout, cv_s)
         write(cid, '(A,I0)') 'thrmset_', i
         write(meta, '(A,A,A,I0,A,I0,A,I0,A,I0)') 'opt=[', trim(opts(j)), '];z=', chem_isos%Z(iso), &
            ';a=', chem_isos%Z_plus_N(iso), ';mix=', mix_t, ';ierr=', ie
         call write_row(unit_no, row_cnt, 'THRM_SET', cid, meta, inb, nin, outb, nout)
      end do
   end subroutine emit_thermohaline

end program gen_turb_r2_oracles
