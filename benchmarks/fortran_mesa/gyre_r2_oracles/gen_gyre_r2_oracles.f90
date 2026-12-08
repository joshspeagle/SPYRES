! SPDX-License-Identifier: GPL-3.0-or-later
!
! Program : gen_gyre_r2_oracles
! Purpose : run MESA 26.4.1's bundled GYRE 8.1 (gyre_mesa_m, evol_model_t,
!           and public library modules) on compact captures of the GYRE
!           inputs of the MESA test cases and standalone kernel grids, and
!           write IEEE-754 hex (Z16.16) oracles for the SPYRES GYRE port
!           (#1572, tracks #170 and #1100).
!
! Usage:
!   gen_gyre_r2_oracles <cases.tsv> <out.tsv>

module gen_gyre_r2_oracles_m

   use const_def, only: dp, standard_cgrav, clight, crad, Msun, Rsun, Lsun
   use gyre_mesa_m
   use gyre_m, only: model_t, evol_model_t, point_t, grid_t, model_par_t, &
      mode_par_t, osc_par_t, rot_par_t, num_par_t, grid_par_t, scan_par_t, &
      orbit_par_t, context_t, read_model_par, init_mesa_model, I_LAST, &
      PI, TWOPI, HALFPI, GOLDEN_R, DEG_TO_RAD, RAD_TO_DEG, &
      G_GRAVITY, C_LIGHT, A_RADIATION, M_SUN, R_SUN, L_SUN, &
      read_constants
   use model_util_m, only: model_coeff_i, model_dcoeff_i, &
      model_coeff_name, model_dcoeff_name, check_model, snap_points
   use math_m, only: init_math
   use freq_m, only: freq_scale
   use ext_m, only: ext_rt, ext_ct, real, cmplx, valid, fraction, exponent
   use status_m, only: STAT_OK, STAT_INVALID_ARGUMENT, STAT_OMEGA_DOMAIN, &
      STAT_ITER_MAX, stat_str
   use string_m, only: split_list
   use cubic_interp_m, only: cubic_interp_rt, cubic_interp_ct
   use linear_interp_m, only: linear_interp_rt, linear_interp_ct
   use deriv_m, only: deriv
   use cheb_fit_m, only: cheb_fit_t
   use minim_m, only: solve_minim
   use root_m, only: solve_root, narrow_bracket, expand_bracket
   use special_m, only: factorial, double_factorial, legendre_P, spherical_Y
   use linalg_m, only: commutator, measure_bandwidth, diagonal, &
      diagonal_matrix, identity_matrix, permutation_matrix, outer_product, &
      partition, linear_solve, matrix_exp, eigen_decompose, sing_decompose
   use tidal_coeff_m, only: tidal_Omega_orb, tidal_R_a
   use tidal_context_m, only: tidal_context_t => context_t
   use forum_m, only: locate, unique_indices
   use ISO_FORTRAN_ENV, only: INT64

   implicit none

   integer, save :: out_unit = -1
   character(64), save :: case_name = ''
   integer, save :: cur_l = 0
   integer, save :: mode_count = 0
   integer, save :: eig_modes = 0
   integer, save :: eig_npts = 0
   logical, save :: with_cutoff = .FALSE.
   character(:), allocatable, save :: line

   character(16), parameter :: UNITS(12) = [character(16) :: &
      'NONE', 'CRITICAL', 'HZ', 'UHZ', 'RAD_PER_SEC', 'CYC_PER_DAY', &
      'ACOUSTIC_DELTA', 'GRAVITY_DELTA', 'UPPER_DELTA', 'LOWER_DELTA', &
      'ROSSBY_I', 'ROSSBY_O']
   character(16), parameter :: CUTOFF_UNITS(2) = [character(16) :: &
      'ACOUSTIC_CUTOFF', 'GRAVITY_CUTOFF']
   character(16), parameter :: FRAMES(3) = [character(16) :: &
      'INERTIAL', 'COROT_I', 'COROT_O']
   character(16), parameter :: MODEL_UNITS(6) = [character(16) :: &
      'NONE', 'CRITICAL', 'HZ', 'UHZ', 'RAD_PER_SEC', 'CYC_PER_DAY']

contains

   function hx(x) result(h)
      real(dp), intent(in) :: x
      character(16)        :: h
      write(h, '(Z16.16)') TRANSFER(x, 0_INT64)
   end function hx

   subroutine start(tag)
      character(*), intent(in) :: tag
      line = TRIM(tag) // CHAR(9) // TRIM(case_name)
   end subroutine start

   subroutine add_s(s)
      character(*), intent(in) :: s
      line = line // CHAR(9) // s
   end subroutine add_s

   subroutine add_i(i)
      integer, intent(in) :: i
      character(24) :: buf
      write(buf, '(I0)') i
      line = line // CHAR(9) // TRIM(buf)
   end subroutine add_i

   subroutine add_r(x)
      real(dp), intent(in) :: x
      line = line // CHAR(9) // hx(x)
   end subroutine add_r

   subroutine add_c(z)
      complex(dp), intent(in) :: z
      line = line // CHAR(9) // hx(REAL(z, dp)) // ' ' // hx(AIMAG(z))
   end subroutine add_c

   subroutine emit()
      write(out_unit, '(A)') line
   end subroutine emit

   function sample_index(i, npts, n) result(j)
      integer, intent(in) :: i, npts, n
      integer             :: j
      if (npts <= 1) then
         j = 1
      else
         j = 1 + (i*(n-1))/(npts-1)
      endif
   end function sample_index

   subroutine set_mesa_constants(mesa_dir)
      character(*), intent(in) :: mesa_dir
      call init_math()
      call set_constant('G_GRAVITY', standard_cgrav)
      call set_constant('C_LIGHT', clight)
      call set_constant('A_RADIATION', crad)
      call set_constant('M_SUN', Msun)
      call set_constant('R_SUN', Rsun)
      call set_constant('L_SUN', Lsun)
      call set_constant('GYRE_DIR', TRIM(mesa_dir)//'/gyre/gyre')
   end subroutine set_mesa_constants

   subroutine load_model(file, global_data, point_data, version)

      character(*), intent(in)           :: file
      real(dp), allocatable, intent(out) :: global_data(:)
      real(dp), allocatable, intent(out) :: point_data(:,:)
      integer, intent(out)               :: version

      integer :: unit, n, k, k_chk, n_col

      open(NEWUNIT=unit, FILE=file, STATUS='OLD', ACTION='READ')
      allocate(global_data(3))
      read(unit, *) n, global_data, version
      select case (version)
      case (1, 19, 101)
         n_col = 18
      case (120)
         n_col = 19
      case default
         stop 'gen_gyre_r2_oracles: unsupported GYRE schema version'
      end select
      allocate(point_data(n_col, n))
      do k = 1, n
         read(unit, *) k_chk, point_data(:, k)
         if (k_chk /= k) stop 'gen_gyre_r2_oracles: index mismatch'
      end do
      close(unit)

   end subroutine load_model

   subroutine coeff_rows(tag, em, pt, j)

      character(*), intent(in)       :: tag
      type(evol_model_t), intent(in) :: em
      type(point_t), intent(in)      :: pt
      integer, intent(in)            :: j

      integer :: i

      call start(tag // '_COEFF')
      call add_i(j)
      call add_i(pt%s)
      call add_r(pt%x)
      do i = 1, I_LAST
         if (em%is_defined(i)) then
            call add_r(em%coeff(i, pt))
         else
            call add_s('U')
         endif
      end do
      call emit()

      call start(tag // '_DCOEFF')
      call add_i(j)
      do i = 1, I_LAST
         if (em%is_defined(i)) then
            call add_r(em%dcoeff(i, pt))
         else
            call add_s('U')
         endif
      end do
      call emit()

      call start(tag // '_PHYS')
      call add_i(j)
      call add_r(em%M_r(pt))
      call add_r(em%P(pt))
      call add_r(em%rho(pt))
      call add_r(em%T(pt))
      if (em%is_vacuum(pt)) then
         call add_i(1)
      else
         call add_i(0)
      endif
      call emit()

   end subroutine coeff_rows

   subroutine model_rows(gyre_in, global_data, point_data, version, npts)

      character(*), intent(in) :: gyre_in
      real(dp), intent(in)     :: global_data(:)
      real(dp), intent(in)     :: point_data(:,:)
      integer, intent(in)      :: version
      integer, intent(in)      :: npts

      type(model_par_t)           :: ml_p
      type(evol_model_t), pointer :: em => null()
      type(grid_t)                :: gr
      type(point_t)               :: pt
      integer                     :: unit, i, j, n, ja, jb
      real(dp)                    :: xa, xb
      real(dp), parameter         :: LAMBDAS(3) = [2._dp, 6._dp, 12._dp]

      open(NEWUNIT=unit, FILE=gyre_in, STATUS='OLD', ACTION='READ')
      call read_model_par(unit, ml_p)
      close(unit)

      call init_mesa_model(ml_p, global_data, point_data, version, em)

      gr = em%grid()
      n = gr%n

      call start('MODEL_GRID')
      call add_i(n)
      call add_i(gr%s_i())
      call add_i(gr%s_o())
      call add_r(gr%x_i())
      call add_r(gr%x_o())
      call emit()

      do i = 0, npts-1
         j = sample_index(i, npts, n)
         call coeff_rows('NODE', em, gr%pt(j), j)
         if (j < n) then
            if (gr%pt(j+1)%s == gr%pt(j)%s .AND. gr%pt(j+1)%x /= gr%pt(j)%x) then
               pt%s = gr%pt(j)%s
               pt%x = 0.5_dp*(gr%pt(j)%x + gr%pt(j+1)%x)
               call coeff_rows('MID', em, pt, j)
               pt%x = 0.75_dp*gr%pt(j)%x + 0.25_dp*gr%pt(j+1)%x
               call coeff_rows('QTR', em, pt, j)
            endif
         endif
      end do

      ja = 1 + (n-1)/4
      jb = 1 + (3*(n-1))/4
      do i = 1, 2
         if (i == 1) then
            xa = gr%x_i()
            xb = gr%x_o()
         else
            xa = gr%pt(ja)%x
            xb = gr%pt(jb)%x
         endif
         call start('DELTA')
         call add_r(xa)
         call add_r(xb)
         call add_r(em%Delta_p(xa, xb))
         do j = 1, SIZE(LAMBDAS)
            call add_r(em%Delta_g(xa, xb, LAMBDAS(j)))
         end do
         call emit()
      end do

      call start('MODEL_FREQ_SCALE')
      do i = 1, SIZE(MODEL_UNITS)
         call add_r(freq_scale(TRIM(MODEL_UNITS(i)), em))
      end do
      call emit()

      deallocate(em)

   end subroutine model_rows

   subroutine user_sub(md, ipar, rpar, retcode)

      type(mode_t), intent(in) :: md
      integer, intent(inout)   :: ipar(:)
      real(dp), intent(inout)  :: rpar(:)
      integer, intent(out)     :: retcode

      type(grid_t)            :: gr
      class(model_t), pointer :: ml
      integer                 :: i, j, k

      mode_count = mode_count + 1

      call start('MODE')
      call add_i(cur_l)
      call add_i(mode_count)
      call add_i(md%l)
      call add_i(md%m)
      call add_i(md%n_p)
      call add_i(md%n_g)
      call add_i(md%n_pg)
      call add_i(md%n)
      call add_i(md%j_ref)
      call emit()

      call start('MODE_GLOBAL')
      call add_i(mode_count)
      call add_c(md%omega)
      call add_c(md%l_i)
      call add_c(md%scl)
      call add_c(fraction(md%discrim))
      call add_i(exponent(md%discrim))
      call add_r(md%E())
      call add_r(md%E_p())
      call add_r(md%E_g())
      call add_r(md%E_norm())
      call add_r(md%E_ratio())
      call add_r(md%H())
      call add_r(md%W())
      call add_r(md%W_eps())
      call add_c(md%Q())
      call add_r(md%tau_ss())
      call add_r(md%tau_tr())
      call add_c(md%zeta())
      call add_r(md%beta())
      call add_c(md%dOmega_rot())
      call add_r(md%eta())
      call add_c(md%lag_T_eff())
      call add_c(md%lag_g_eff())
      call add_r(md%f_T())
      call add_r(md%f_g())
      call add_r(md%psi_T())
      call add_r(md%psi_g())
      call add_c(md%omega_int())
      call emit()

      call start('MODE_FREQ')
      call add_i(mode_count)
      do i = 1, SIZE(UNITS)
         call add_c(md%freq(TRIM(UNITS(i))))
      end do
      if (with_cutoff) then
         do i = 1, SIZE(CUTOFF_UNITS)
            call add_c(md%freq(TRIM(CUTOFF_UNITS(i))))
         end do
      endif
      do i = 1, SIZE(FRAMES)
         call add_c(md%freq('HZ', TRIM(FRAMES(i))))
      end do
      do i = 1, SIZE(UNITS)
         call add_r(md%dfreq_rot(TRIM(UNITS(i))))
      end do
      call emit()

      if (mode_count <= eig_modes) then

         gr = md%grid()
         ml => md%model()

         do k = 0, eig_npts-1

            j = sample_index(k, eig_npts, md%n)

            call start('MODE_EIG')
            call add_i(mode_count)
            call add_i(j)
            call add_i(gr%pt(j)%s)
            call add_r(md%x(j))
            do i = 1, 6
               call add_c(md%y_i(i, j))
            end do
            call add_c(md%xi_r(j))
            call add_c(md%xi_h(j))
            call add_c(md%eul_Phi(j))
            call add_c(md%deul_Phi(j))
            call add_c(md%lag_S(j))
            call add_c(md%lag_L(j))
            call add_c(md%eul_P(j))
            call add_c(md%lag_P(j))
            call add_c(md%eul_rho(j))
            call add_c(md%lag_rho(j))
            call add_c(md%eul_T(j))
            call add_c(md%lag_T(j))
            call add_c(md%lambda(j))
            call emit()

            call start('MODE_EIG_D')
            call add_i(mode_count)
            call add_i(j)
            call add_r(md%dE_dx(j))
            call add_r(md%dW_dx(j))
            call add_r(md%dW_eps_dx(j))
            call add_c(md%dQ_dx(j))
            if (ml%is_vacuum(gr%pt(j))) then
               call add_s('V')
            else
               call add_c(md%dzeta_dx(j))
            endif
            call add_r(md%dbeta_dx(j))
            call add_r(md%dtau_ss_dx(j))
            call add_r(md%dtau_tr_dx(j))
            call add_c(md%Yt_1(j))
            call add_c(md%Yt_2(j))
            call add_c(md%I_0(j))
            call add_c(md%I_1(j))
            call add_r(md%alpha_0(j))
            call add_r(md%alpha_1(j))
            call add_i(md%prop_type(j))
            call emit()

         end do

      endif

      retcode = 0

   end subroutine user_sub

   ! Kernel test callbacks

   function poly_r(x) result(f)
      real(dp), intent(in) :: x
      real(dp)             :: f
      f = 1.0_dp - 2.0_dp*x + 0.5_dp*x*x + 0.25_dp*x*x*x
   end function poly_r

   subroutine eval_quad_min_r(x, f, stat)
      real(dp), intent(in) :: x
      real(dp), intent(out) :: f
      integer, intent(out)  :: stat
      f = (x - 1.375_dp)*(x - 1.375_dp) + 0.25_dp
      stat = STAT_OK
   end subroutine eval_quad_min_r

   subroutine eval_quad_min_xr(x, f, stat)
      type(ext_rt), intent(in) :: x
      type(ext_rt), intent(out) :: f
      integer, intent(out)      :: stat
      f = (x - ext_rt(1.375_dp))*(x - ext_rt(1.375_dp)) + ext_rt(0.25_dp)
      stat = STAT_OK
   end subroutine eval_quad_min_xr

   subroutine eval_root_r(x, f, stat)
      real(dp), intent(in) :: x
      real(dp), intent(out) :: f
      integer, intent(out)  :: stat
      f = x*x - 2.0_dp
      stat = STAT_OK
   end subroutine eval_root_r

   subroutine eval_root_xr(x, f, stat)
      type(ext_rt), intent(in) :: x
      type(ext_rt), intent(out) :: f
      integer, intent(out)      :: stat
      f = x*x - ext_rt(2.0_dp)
      stat = STAT_OK
   end subroutine eval_root_xr

   subroutine eval_root_c(z, f, stat)
      complex(dp), intent(in) :: z
      complex(dp), intent(out) :: f
      integer, intent(out)     :: stat
      f = z*z - CMPLX(1.0_dp, 2.0_dp, kind=dp)
      stat = STAT_OK
   end subroutine eval_root_c

   subroutine eval_root_cx(z, f, stat)
      type(ext_ct), intent(in) :: z
      type(ext_ct), intent(out) :: f
      integer, intent(out)      :: stat
      f = z*z - ext_ct(CMPLX(1.0_dp, 2.0_dp, kind=dp))
      stat = STAT_OK
   end subroutine eval_root_cx

   subroutine emit_kernels(mesa_dir)

      character(*), intent(in) :: mesa_dir

      integer :: i, j, unit, stat, n_iter, n_l, n_u
      character(64), allocatable :: elems(:)
      type(ext_rt) :: rx1, rx2, rx_a, rx_b, rx_c, rx_res, rx_fa, rx_fb, rx_fc
      type(ext_ct) :: cx1, cx2, cx_a, cx_b, cx_res, cx_fa, cx_fb
      complex(dp)  :: z1, z2, z_a, z_b, z_res, z_fa, z_fb
      real(dp)     :: x, xa, xb, xc, x_res, fa, fb, fc
      type(grid_t) :: gr, gr2
      type(point_t) :: pt
      logical      :: mask(6)
      real(dp)     :: xg(6), fg(6), df(6)
      complex(dp)  :: fcg(6), dfc(6)
      type(cubic_interp_rt) :: ci_r
      type(cubic_interp_ct) :: ci_c
      type(linear_interp_rt) :: li_r
      type(linear_interp_ct) :: li_c
      type(cheb_fit_t) :: cb1, cb2, cb3, cb4
      type(num_par_t) :: nm_p
      real(dp) :: a3(3,3), b3(3,3), v3(3), w3(3), diag3(3), mat3(3,3), bv(3), bm(3,2)
      complex(dp) :: ac3(3,3), bc3(3,3), vc3(3), wc3(3), diagc3(3), matc3(3,3)
      real(dp) :: a2(2,2), s2(2), u2(2,2), vt2(2,2)
      complex(dp) :: lam2(2), vl2(2,2), vr2(2,2), ac2(2,2), lac2(2), vlc2(2,2), vrc2(2,2), uc2(2,2), vtc2(2,2)
      integer :: ipiv(4), loc, idx_u(5)
      real(dp) :: p4(4,4), xs_u(5), xs_s(5)
      logical :: lv(3), lw(2), lm(3,2)
      type(model_par_t) :: ml_p
      type(mode_par_t), allocatable :: md_p(:)
      type(osc_par_t), allocatable :: os_p(:)
      type(rot_par_t), allocatable :: rt_p(:)
      type(num_par_t), allocatable :: nm_pa(:)
      type(grid_par_t), allocatable :: gr_p(:)
      type(scan_par_t), allocatable :: sc_p(:)
      type(orbit_par_t) :: or_p
      type(context_t) :: cx_t
      type(evol_model_t), pointer :: em => null()
      real(dp), allocatable :: global_data(:), point_data(:,:)
      integer :: version
      integer, parameter :: CODES(5) = [STAT_OK, STAT_INVALID_ARGUMENT, STAT_OMEGA_DOMAIN, STAT_ITER_MAX, 99]
      character(12), parameter :: C_NAMES(18) = [character(12) :: &
         'V_2', 'A*', 'U', 'c_1', 'Gamma_1', 'nabla', 'nabla_ad', 'beta_rad', &
         'c_rad', 'c_thn', 'c_thk', 'c_eps', 'c_egv', 'eps_rho', 'eps_T', &
         'kap_rho', 'kap_T', 'Omega_rot']

      case_name = 'kernels'

      ! Constants & read_constants
      open(NEWUNIT=unit, FILE='fixtures/constants.in', STATUS='OLD', ACTION='READ')
      call read_constants(unit)
      close(unit)
      call start('K_CONSTANTS')
      call add_r(PI); call add_r(TWOPI); call add_r(HALFPI); call add_r(GOLDEN_R)
      call add_r(DEG_TO_RAD); call add_r(RAD_TO_DEG)
      call add_r(G_GRAVITY); call add_r(C_LIGHT); call add_r(A_RADIATION)
      call add_r(M_SUN); call add_r(R_SUN); call add_r(L_SUN)
      call emit()
      call set_mesa_constants(mesa_dir)

      ! Status & strings & plain freq_scale
      call start('K_STATUS')
      do i = 1, SIZE(CODES)
         call add_s(TRIM(stat_str(CODES(i))))
      end do
      call emit()

      elems = split_list('a,b,a,c,,b', ',', unique=.FALSE.)
      call start('K_SPLIT_ALL')
      call add_i(SIZE(elems))
      do i = 1, SIZE(elems); call add_s(TRIM(elems(i))); end do
      call emit()

      elems = split_list('a,b,a,c,,b', ',', unique=.TRUE.)
      call start('K_SPLIT_UNIQ')
      call add_i(SIZE(elems))
      do i = 1, SIZE(elems); call add_s(TRIM(elems(i))); end do
      call emit()

      call start('K_FREQ_PLAIN')
      call add_r(freq_scale('NONE'))
      call add_r(freq_scale('CRITICAL'))
      call emit()

      ! ext_real & ext_complex remaining operators
      rx1 = ext_rt(1.5_dp)
      rx2 = ext_rt(-0.25_dp)
      z1 = CMPLX(1.25_dp, -0.75_dp, kind=dp)
      z2 = CMPLX(-0.5_dp, 2.0_dp, kind=dp)
      cx1 = ext_ct(z1)
      cx2 = ext_ct(z2)
      rx_a = ext_rt(CMPLX(3.25_dp, -1.5_dp, kind=dp))
      call start('K_EXT')
      call add_r(fraction(rx_a)); call add_i(exponent(rx_a))
      call add_i(MERGE(1, 0, rx1 /= rx2)); call add_i(MERGE(1, 0, rx1 /= rx1))
      call add_c(fraction(cx1)); call add_i(exponent(cx1))
      call add_i(MERGE(1, 0, valid(cx1)))
      ! c_cx, rx_cx, cx_rx, cx_c, cx_r, r_cx
      call add_c(cmplx(z1 + cx2)); call add_c(cmplx(z1 - cx2))
      call add_c(cmplx(z1 * cx2)); call add_c(cmplx(z1 / cx2))
      call add_i(MERGE(1, 0, z1 == cx1)); call add_i(MERGE(1, 0, z1 /= cx2))
      call add_c(cmplx(rx1 + cx2)); call add_c(cmplx(rx1 - cx2))
      call add_c(cmplx(rx1 * cx2)); call add_c(cmplx(rx1 / cx2))
      call add_i(MERGE(1, 0, rx1 == cx2)); call add_i(MERGE(1, 0, rx1 /= cx2))
      call add_c(cmplx(cx1 + rx2)); call add_c(cmplx(cx1 - rx2))
      call add_c(cmplx(cx1 * rx2)); call add_c(cmplx(cx1 / rx2))
      call add_c(cmplx(cx1 + z2)); call add_c(cmplx(cx1 * z2))
      call add_c(cmplx(cx1 / 2.5_dp)); call add_c(cmplx(2.5_dp / cx1))
      call emit()

      ! order_m: locate & unique_indices
      xs_u = [0.0_dp, 0.25_dp, 0.5_dp, 0.75_dp, 1.0_dp]
      xs_s = [0.0_dp, 0.3_dp, 0.3_dp, 0.8_dp, 1.0_dp]
      call start('K_ORDER')
      call locate(xs_u, 0.5_dp, loc); call add_i(loc)
      call locate(xs_s, 0.3_dp, loc, right=.FALSE.); call add_i(loc)
      call locate(xs_s, 0.3_dp, loc, right=.TRUE.); call add_i(loc)
      call emit()
      block
         integer, allocatable :: uq(:)
         uq = unique_indices([30_dp, 10_dp, 30_dp, 20_dp, 10_dp])
         call start('K_UNIQ_IDX')
         call add_i(SIZE(uq))
         do i = 1, SIZE(uq); call add_i(uq(i)); end do
         call emit()
      end block

      ! grid_m: grid_t_split_, pt_x, s_x, j_s_i, j_s_o
      gr = grid_t([0.0_dp, 0.25_dp, 0.5_dp, 0.5_dp, 0.75_dp, 1.0_dp])
      mask = [.FALSE., .TRUE., .FALSE., .TRUE., .FALSE., .FALSE.]
      gr2 = grid_t(gr, mask)
      call start('K_GRID')
      call add_i(gr2%n); call add_i(gr%j_s_i(1)); call add_i(gr%j_s_o(1))
      call add_i(gr%j_s_i(2)); call add_i(gr%j_s_o(2))
      call add_i(gr%s_x(0.5_dp, back=.FALSE.)); call add_i(gr%s_x(0.5_dp, back=.TRUE.))
      pt = gr%pt_x(0.5_dp, back=.FALSE.); call add_i(pt%s); call add_r(pt%x)
      pt = gr%pt_x(0.5_dp, back=.TRUE.); call add_i(pt%s); call add_r(pt%x)
      do i = 1, gr2%n
         call add_i(gr2%pt(i)%s); call add_r(gr2%pt(i)%x)
      end do
      call emit()

      ! interp: deriv (MONO, SPLINE, FINDIFF), cubic_interp, linear_interp
      xg = [0.0_dp, 0.15_dp, 0.35_dp, 0.6_dp, 0.85_dp, 1.0_dp]
      fg = [1.0_dp, 1.2_dp, 1.55_dp, 1.4_dp, 1.9_dp, 2.3_dp]
      fcg = [CMPLX(1.0_dp, 0.2_dp, dp), CMPLX(1.2_dp, -0.1_dp, dp), &
             CMPLX(1.55_dp, 0.4_dp, dp), CMPLX(1.4_dp, 0.3_dp, dp), &
             CMPLX(1.9_dp, -0.2_dp, dp), CMPLX(2.3_dp, 0.5_dp, dp)]
      call start('K_INTERP')
      df = deriv(xg, fg, 'MONO')
      do i = 1, 6; call add_r(df(i)); end do
      df = deriv(xg, fg, 'SPLINE')
      do i = 1, 6; call add_r(df(i)); end do
      df = deriv(xg, fg, 'FINDIFF')
      do i = 1, 6; call add_r(df(i)); end do
      dfc = deriv(xg, fcg, 'SPLINE')
      do i = 1, 6; call add_c(dfc(i)); end do
      dfc = deriv(xg, fcg, 'FINDIFF')
      do i = 1, 6; call add_c(dfc(i)); end do
      ci_r = cubic_interp_rt(xg, fg, 'SPLINE')
      ci_c = cubic_interp_ct(xg, fcg, 'FINDIFF')
      call ci_r%get_x_min(x_res); call add_r(x_res)
      call ci_r%get_x_max(x_res); call add_r(x_res)
      call ci_r%eval_f(0.45_dp, x_res); call add_r(x_res)
      call ci_r%eval_df_dx(0.45_dp, x_res); call add_r(x_res)
      call ci_c%get_x_min(x_res); call add_r(x_res)
      call ci_c%get_x_max(x_res); call add_r(x_res)
      call ci_c%eval_f(0.45_dp, z_res); call add_c(z_res)
      call ci_c%eval_df_dx(0.45_dp, z_res); call add_c(z_res)
      li_r = linear_interp_rt(xg, fg)
      li_c = linear_interp_ct(xg, fcg)
      call li_r%get_x_min(x_res); call add_r(x_res)
      call li_r%get_x_max(x_res); call add_r(x_res)
      call li_r%eval_f(0.45_dp, x_res); call add_r(x_res)
      call li_r%eval_df_dx(xg(1), x_res); call add_r(x_res)
      call li_r%eval_df_dx(xg(6), x_res); call add_r(x_res)
      call li_c%get_x_min(x_res); call add_r(x_res)
      call li_c%get_x_max(x_res); call add_r(x_res)
      call li_c%eval_f(0.45_dp, z_res); call add_c(z_res)
      call li_c%eval_df_dx(xg(1), z_res); call add_c(z_res)
      call li_c%eval_df_dx(xg(6), z_res); call add_c(z_res)
      call emit()

      ! cheb_fit_m
      cb1 = cheb_fit_t(-1.0_dp, 2.0_dp, 8, poly_r)
      cb2 = cheb_fit_t(-1.0_dp, 2.0_dp, 1.0E-12_dp, poly_r)
      cb3 = cheb_fit_t(-1.0_dp, 2.0_dp, [1.0_dp, 0.5_dp, 2.0_dp, -1.0_dp, 0.25_dp])
      cb4 = cheb_fit_t(-1.0_dp, 2.0_dp, [1.0_dp, -0.5_dp, 0.25_dp, 0.125_dp])
      call start('K_CHEB')
      call add_r(cb1%eval(0.35_dp)); call add_c(cb1%eval(CMPLX(0.35_dp, 0.2_dp, dp)))
      call add_r(cb2%eval(0.35_dp)); call add_c(cb2%eval(CMPLX(0.35_dp, -0.2_dp, dp)))
      call add_r(cb3%eval(0.35_dp)); call add_c(cb3%eval(CMPLX(0.35_dp, 0.1_dp, dp)))
      call add_r(cb4%eval(0.35_dp)); call add_c(cb4%eval(CMPLX(0.35_dp, -0.1_dp, dp)))
      call emit()

      ! minim_m & root_m
      nm_p = num_par_t()
      call start('K_MINIM_ROOT')
      xa = 0.0_dp; xb = 1.0_dp; xc = 3.0_dp
      call solve_minim(eval_quad_min_r, xa, xb, xc, 1.0E-10_dp, nm_p, x_res, stat, n_iter=n_iter)
      call add_r(x_res); call add_i(stat); call add_i(n_iter)
      rx_a = ext_rt(0.0_dp); rx_b = ext_rt(1.0_dp); rx_c = ext_rt(3.0_dp)
      call solve_minim(eval_quad_min_xr, rx_a, rx_b, rx_c, ext_rt(1.0E-10_dp), nm_p, rx_res, stat, n_iter=n_iter)
      call add_r(real(rx_res)); call add_i(stat); call add_i(n_iter)

      xa = 1.1_dp; xb = 1.2_dp
      call expand_bracket(eval_root_r, xa, xb, stat, f_x_a=fa, f_x_b=fb)
      call add_r(xa); call add_r(xb); call add_i(stat)
      call solve_root(eval_root_r, xa, xb, 1.0E-12_dp, nm_p, x_res, stat, n_iter=n_iter, f_x_a=fa, f_x_b=fb)
      call add_r(x_res); call add_i(stat); call add_i(n_iter)

      rx_a = ext_rt(1.1_dp); rx_b = ext_rt(1.2_dp)
      call expand_bracket(eval_root_xr, rx_a, rx_b, stat, f_x_a=rx_fa, f_x_b=rx_fb)
      call add_r(real(rx_a)); call add_r(real(rx_b)); call add_i(stat)
      call solve_root(eval_root_xr, rx_a, rx_b, ext_rt(1.0E-12_dp), nm_p, rx_res, stat, n_iter=n_iter, f_x_a=rx_fa, f_x_b=rx_fb)
      call add_r(real(rx_res)); call add_i(stat); call add_i(n_iter)

      nm_p%c_root_solver = 'SECANT'
      z_a = CMPLX(1.0_dp, 0.5_dp, dp); z_b = CMPLX(1.5_dp, 1.0_dp, dp)
      call solve_root(eval_root_c, z_a, z_b, 1.0E-12_dp, nm_p, z_res, stat, n_iter=n_iter)
      call add_c(z_res); call add_i(stat); call add_i(n_iter)
      cx_a = ext_ct(z_a); cx_b = ext_ct(z_b)
      call solve_root(eval_root_cx, cx_a, cx_b, ext_rt(1.0E-12_dp), nm_p, cx_res, stat, n_iter=n_iter)
      call add_c(cmplx(cx_res)); call add_i(stat); call add_i(n_iter)

      nm_p%c_root_solver = 'RIDDERS'
      z_a = CMPLX(1.0_dp, 0.5_dp, dp); z_b = CMPLX(1.5_dp, 1.0_dp, dp)
      call expand_bracket(eval_root_c, z_a, z_b, 1.0E-12_dp, stat, f_z_a=z_fa, f_z_b=z_fb)
      call add_c(z_a); call add_c(z_b); call add_i(stat)
      call solve_root(eval_root_c, z_a, z_b, 1.0E-12_dp, nm_p, z_res, stat, n_iter=n_iter, f_z_a=z_fa, f_z_b=z_fb)
      call add_c(z_res); call add_i(stat); call add_i(n_iter)
      call emit()

      ! special_m
      call start('K_SPECIAL')
      do i = 0, 11; call add_r(factorial(i)); end do
      do i = -1, 10; call add_r(double_factorial(i)); end do
      do i = 0, 3
         do j = -i, i
            call add_r(legendre_P(i, j, -0.35_dp))
            call add_c(spherical_Y(i, j, 0.7_dp, 0.4_dp))
         end do
      end do
      call emit()

      ! linalg_m
      a3 = RESHAPE([1.0_dp, 2.0_dp, 0.0_dp, -1.0_dp, 3.0_dp, 4.0_dp, 0.5_dp, 0.0_dp, 2.0_dp], [3,3])
      b3 = RESHAPE([0.0_dp, 1.0_dp, -2.0_dp, 2.0_dp, 0.0_dp, 1.0_dp, -1.0_dp, 3.0_dp, 1.0_dp], [3,3])
      v3 = [1.0_dp, -2.0_dp, 0.5_dp]; w3 = [2.0_dp, 1.5_dp, -1.0_dp]
      bv = [1.0_dp, 2.0_dp, 3.0_dp]
      bm = RESHAPE([1.0_dp, 2.0_dp, 3.0_dp, -1.0_dp, 0.5_dp, 2.0_dp], [3,2])
      ac3 = RESHAPE([CMPLX(1.0_dp, 0.5_dp, dp), CMPLX(2.0_dp, -1.0_dp, dp), CMPLX(0.0_dp, 0.0_dp, dp), &
                     CMPLX(-1.0_dp, 0.25_dp, dp), CMPLX(3.0_dp, 1.0_dp, dp), CMPLX(4.0_dp, -0.5_dp, dp), &
                     CMPLX(0.5_dp, 1.0_dp, dp), CMPLX(0.0_dp, 0.0_dp, dp), CMPLX(2.0_dp, -1.5_dp, dp)], [3,3])
      bc3 = RESHAPE([CMPLX(0.0_dp, 1.0_dp, dp), CMPLX(1.0_dp, -0.5_dp, dp), CMPLX(-2.0_dp, 0.0_dp, dp), &
                     CMPLX(2.0_dp, 0.5_dp, dp), CMPLX(0.0_dp, -1.0_dp, dp), CMPLX(1.0_dp, 2.0_dp, dp), &
                     CMPLX(-1.0_dp, 0.0_dp, dp), CMPLX(3.0_dp, -0.5_dp, dp), CMPLX(1.0_dp, 1.0_dp, dp)], [3,3])
      vc3 = [CMPLX(1.0_dp, 0.5_dp, dp), CMPLX(-2.0_dp, 1.0_dp, dp), CMPLX(0.5_dp, -0.25_dp, dp)]
      wc3 = [CMPLX(2.0_dp, -0.5_dp, dp), CMPLX(1.5_dp, 0.25_dp, dp), CMPLX(-1.0_dp, 1.0_dp, dp)]
      call start('K_LINALG')
      mat3 = commutator(a3, b3)
      do i = 1, 9; call add_r(mat3(MOD(i-1,3)+1, (i-1)/3+1)); end do
      matc3 = commutator(ac3, bc3)
      do i = 1, 9; call add_c(matc3(MOD(i-1,3)+1, (i-1)/3+1)); end do
      call measure_bandwidth(a3, n_l, n_u); call add_i(n_l); call add_i(n_u)
      call measure_bandwidth(ac3, n_l, n_u); call add_i(n_l); call add_i(n_u)
      diag3 = diagonal(a3)
      do i = 1, 3; call add_r(diag3(i)); end do
      diagc3 = diagonal(ac3)
      do i = 1, 3; call add_c(diagc3(i)); end do
      mat3 = diagonal_matrix(v3)
      do i = 1, 9; call add_r(mat3(MOD(i-1,3)+1, (i-1)/3+1)); end do
      matc3 = diagonal_matrix(vc3)
      do i = 1, 9; call add_c(matc3(MOD(i-1,3)+1, (i-1)/3+1)); end do
      p4 = identity_matrix(4)
      do i = 1, 16; call add_r(p4(MOD(i-1,4)+1, (i-1)/4+1)); end do
      ipiv = [3, 4, 3, 4]
      p4 = permutation_matrix(ipiv)
      do i = 1, 16; call add_r(p4(MOD(i-1,4)+1, (i-1)/4+1)); end do
      mat3 = outer_product(v3, w3)
      do i = 1, 9; call add_r(mat3(MOD(i-1,3)+1, (i-1)/3+1)); end do
      matc3 = outer_product(vc3, wc3)
      do i = 1, 9; call add_c(matc3(MOD(i-1,3)+1, (i-1)/3+1)); end do
      lv = [.TRUE., .FALSE., .TRUE.]; lw = [.FALSE., .TRUE.]
      lm = outer_product(lv, lw)
      do i = 1, 6; call add_i(MERGE(1, 0, lm(MOD(i-1,3)+1, (i-1)/3+1))); end do
      block
         real(dp) :: pr(2,1)
         complex(dp) :: pc(2,1)
         call partition(a3, lv, [ .FALSE., .TRUE., .FALSE. ], pr)
         call add_r(pr(1,1)); call add_r(pr(2,1))
         call partition(ac3, lv, [ .FALSE., .TRUE., .FALSE. ], pc)
         call add_c(pc(1,1)); call add_c(pc(2,1))
      end block
      bv = linear_solve(a3, bv)
      do i = 1, 3; call add_r(bv(i)); end do
      bm = linear_solve(a3, bm)
      do i = 1, 6; call add_r(bm(MOD(i-1,3)+1, (i-1)/3+1)); end do
      matc3 = matrix_exp(ac3, 0.25_dp)
      do i = 1, 9; call add_c(matc3(MOD(i-1,3)+1, (i-1)/3+1)); end do
      a2 = RESHAPE([1.0_dp, 0.5_dp, -0.25_dp, 2.0_dp], [2,2])
      call eigen_decompose(a2, lam2, vl2, vr2)
      do i = 1, 2; call add_c(lam2(i)); end do
      do i = 1, 4; call add_c(vl2(MOD(i-1,2)+1, (i-1)/2+1)); end do
      do i = 1, 4; call add_c(vr2(MOD(i-1,2)+1, (i-1)/2+1)); end do
      ac2 = RESHAPE([CMPLX(1.0_dp, 0.5_dp, dp), CMPLX(0.5_dp, -0.25_dp, dp), &
                     CMPLX(-0.25_dp, 0.5_dp, dp), CMPLX(2.0_dp, -1.0_dp, dp)], [2,2])
      call eigen_decompose(ac2, lac2, vlc2, vrc2)
      do i = 1, 2; call add_c(lac2(i)); end do
      do i = 1, 4; call add_c(vlc2(MOD(i-1,2)+1, (i-1)/2+1)); end do
      do i = 1, 4; call add_c(vrc2(MOD(i-1,2)+1, (i-1)/2+1)); end do
      call sing_decompose(a2, s2, u2, vt2)
      do i = 1, 2; call add_r(s2(i)); end do
      do i = 1, 4; call add_r(u2(MOD(i-1,2)+1, (i-1)/2+1)); end do
      do i = 1, 4; call add_r(vt2(MOD(i-1,2)+1, (i-1)/2+1)); end do
      call sing_decompose(ac2, s2, uc2, vtc2)
      do i = 1, 2; call add_r(s2(i)); end do
      do i = 1, 4; call add_c(uc2(MOD(i-1,2)+1, (i-1)/2+1)); end do
      do i = 1, 4; call add_c(vtc2(MOD(i-1,2)+1, (i-1)/2+1)); end do
      call emit()

      ! model_util_m & gyre_mesa_m (read_model, get_par, set_par) & tidal_* & set_Omega_rot
      call start('K_MODEL_UTIL')
      do i = 1, SIZE(C_NAMES)
         j = model_coeff_i(TRIM(C_NAMES(i)))
         call add_i(j)
         call add_i(model_dcoeff_i('d' // TRIM(C_NAMES(i))))
         call add_s(TRIM(model_coeff_name(j)))
         call add_s(TRIM(model_dcoeff_name(j)))
      end do
      call emit()

      call init('fixtures/ms.in')
      call set_mesa_constants(mesa_dir)
      call get_par(model_par=ml_p, mode_par=md_p, osc_par=os_p, rot_par=rt_p, &
         num_par=nm_pa, grid_par=gr_p, scan_par=sc_p)
      call set_par(model_par=ml_p, mode_par=md_p, osc_par=os_p, rot_par=rt_p, &
         num_par=nm_pa, grid_par=gr_p, scan_par=sc_p)
      call read_model('fixtures/ms.gyre')
      call load_model('fixtures/ms.gyre', global_data, point_data, version)
      call init_mesa_model(ml_p, global_data, point_data, version, em)
      gr = em%grid()
      or_p = orbit_par_t(Omega_orb=0.25_dp, q=0.8_dp, e=0.3_dp)
      rt_p(1)%Omega_rot_source = 'ORBIT'
      rt_p(1)%Omega_rot_units = 'SYNC'
      rt_p(1)%Omega_rot = 1.2_dp
      cx_t = tidal_context_t(em, gr, md_p(1), or_p, os_p(1), rt_p(1))
      call start('K_TIDAL_CTX')
      call add_r(tidal_Omega_orb(em, or_p))
      call add_r(tidal_R_a(em, or_p))
      call add_r(cx_t%Omega_rot(gr%pt_o()))
      rt_p(1)%Omega_rot_units = 'PSEUDO-SYNC'
      cx_t = tidal_context_t(em, gr, md_p(1), or_p, os_p(1), rt_p(1))
      call add_r(cx_t%Omega_rot(gr%pt_o()))
      call cx_t%set_Omega_rot(0.42_dp)
      call add_r(cx_t%Omega_rot(gr%pt_o()))
      call add_i(SIZE(md_p))
      call add_i(SIZE(os_p))
      call emit()
      deallocate(em, global_data, point_data)
      call final()

   end subroutine emit_kernels

end module gen_gyre_r2_oracles_m

program gen_gyre_r2_oracles

   use gen_gyre_r2_oracles_m

   implicit none

   character(4096)       :: cases_file, out_file, mesa_dir, raw
   character(256)        :: name, model_file, gyre_in, l_list
   real(dp), allocatable :: global_data(:)
   real(dp), allocatable :: point_data(:,:)
   integer               :: version, ios, i, n_l, cunit, probe_npts, icut
   integer               :: l_vals(16)
   integer               :: ipar(1)
   real(dp)              :: rpar(1)
   character(256)        :: sdk_ver

   if (COMMAND_ARGUMENT_COUNT() /= 2) stop 'usage: gen_gyre_r2_oracles cases.tsv out.tsv'
   call GET_COMMAND_ARGUMENT(1, cases_file)
   call GET_COMMAND_ARGUMENT(2, out_file)

   call GET_ENVIRONMENT_VARIABLE('MESA_DIR', mesa_dir)
   call GET_ENVIRONMENT_VARIABLE('MESASDK_VERSION_STR', sdk_ver)
   if (LEN_TRIM(sdk_ver) == 0) sdk_ver = 'unknown'

   call set_mesa_constants(TRIM(mesa_dir))

   open(NEWUNIT=out_unit, FILE=TRIM(out_file), STATUS='REPLACE', ACTION='WRITE')
   write(out_unit, '(A)') '# SPYRES MESA 26.4.1 GYRE 8.1 R2 oracle vectors (#1572, tracks #170 and #1100)'
   write(out_unit, '(A)') '# mesa_version: r26.4.1'
   write(out_unit, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write(out_unit, '(A)') '# gyre_version: 8.1 (bundled with MESA 26.4.1)'
   write(out_unit, '(A)') '# mesasdk_version: ' // TRIM(sdk_ver)
   write(out_unit, '(A)') '# compiler: ' // 'gfortran (MESA SDK)'
   write(out_unit, '(A)') '# math_backend: CRMATH; LAPACK/BLAS from the SDK crmath math slot'
   write(out_unit, '(A)') '# inputs: fixtures/*.gyre (pulse_tap captures, point subsets) and fixtures/*.in'
   write(out_unit, '(A)') '# format: tab-separated records; reals as Z16.16 IEEE-754 binary64 hex,'
   write(out_unit, '(A)') '#         complex as "re im", U = undefined coefficient, V = vacuum point'

   open(NEWUNIT=cunit, FILE=TRIM(cases_file), STATUS='OLD', ACTION='READ')

   case_loop : do

      read(cunit, '(A)', IOSTAT=ios) raw
      if (ios /= 0) exit case_loop
      if (LEN_TRIM(raw) == 0) cycle case_loop
      if (raw(1:1) == '#') cycle case_loop

      read(raw, *) name, model_file, gyre_in, l_list, eig_modes, eig_npts, probe_npts, icut
      case_name = name
      with_cutoff = icut /= 0

      call start('CASE')
      call add_s(TRIM(model_file))
      call add_s(TRIM(gyre_in))
      call add_s(TRIM(l_list))
      call add_i(eig_modes)
      call add_i(eig_npts)
      call add_i(probe_npts)
      call add_i(icut)
      call emit()

      call load_model('fixtures/' // TRIM(model_file), global_data, point_data, version)

      call model_rows('fixtures/' // TRIM(gyre_in), global_data, point_data, version, probe_npts)

      if (TRIM(l_list) /= '-') then

         n_l = 1
         do i = 1, LEN_TRIM(l_list)
            if (l_list(i:i) == ':') then
               n_l = n_l + 1
               l_list(i:i) = ','
            endif
         end do
         read(l_list, *, IOSTAT=ios) l_vals(:n_l)
         if (ios /= 0) stop 'gen_gyre_r2_oracles: bad l list'

         call init('fixtures/' // TRIM(gyre_in))
         call set_mesa_constants(TRIM(mesa_dir))
         call set_model(global_data, point_data, version)

         do i = 1, n_l
            cur_l = l_vals(i)
            mode_count = 0
            call start('GET_MODES')
            call add_i(cur_l)
            call emit()
            call get_modes(l_vals(i), user_sub, ipar, rpar)
            call start('END_MODES')
            call add_i(cur_l)
            call add_i(mode_count)
            call emit()
         end do

         call final()

      endif

      deallocate(global_data, point_data)

   end do case_loop

   close(cunit)

   call emit_kernels(TRIM(mesa_dir))

   close(out_unit)

end program gen_gyre_r2_oracles
