! SPDX-License-Identifier: GPL-3.0-or-later
! -----------------------------------------------------------------------------
! Program: gen_num_r2_oracles
!
! Generates `mesa_26_4_1_num_r2_oracles.tsv` directly from compiled upstream
! Fortran MESA release 26.4.1 (`libnum.a` and dependencies) for Round-2-A
! `num` grid & unit parity (#1525).
! -----------------------------------------------------------------------------

module num_r2_support
   use, intrinsic :: iso_fortran_env, only: int32, int64
   use const_def, only: dp, sp, qp
   use auto_diff, only: auto_diff_real_star_order1
   implicit none
contains
   pure function hex64(x) result(s)
      real(dp), intent(in) :: x
      character(len=16) :: s
      write (s, '(Z16.16)') transfer(x, 0_int64)
   end function hex64

   pure function hex32(x) result(s)
      real(sp), intent(in) :: x
      character(len=8) :: s
      write (s, '(Z8.8)') transfer(x, 0_int32)
   end function hex32

   pure function hex128(x) result(s)
      real(qp), intent(in) :: x
      character(len=32) :: s
      integer(int64) :: w(2)
      w = transfer(x, [0_int64, 0_int64])
      write (s, '(Z16.16,Z16.16)') w(2), w(1)
   end function hex128

   subroutine emit_row(u, rc, sec, cid, payload)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      character(len=*), intent(in) :: sec, cid, payload
      character(len=1) :: tab
      tab = achar(9)
      rc = rc + 1
      if (len_trim(payload) > 0) then
         write (u, '(A,A,A,A,A)') trim(sec), tab, trim(cid), tab, trim(payload)
      else
         write (u, '(A,A,A)') trim(sec), tab, trim(cid)
      end if
   end subroutine emit_row

   function pack_hex64(a, n) result(buf)
      integer, intent(in) :: n
      real(dp), intent(in) :: a(n)
      character(len=max(1, 17*n)) :: buf
      integer :: i
      buf = ''
      do i = 1, n
         if (i == 1) then
            buf = hex64(a(i))
         else
            buf = trim(buf)//' '//hex64(a(i))
         end if
      end do
   end function pack_hex64

   function pack_i32(a, n) result(buf)
      integer, intent(in) :: n
      integer, intent(in) :: a(n)
      character(len=max(1, 16*n)) :: buf
      character(len=16) :: tmp
      integer :: i
      buf = ''
      do i = 1, n
         write (tmp, '(I0)') a(i)
         if (i == 1) then
            buf = trim(tmp)
         else
            buf = trim(buf)//' '//trim(tmp)
         end if
      end do
   end function pack_i32

   function pack_adr(a) result(buf)
      type(auto_diff_real_star_order1), intent(in) :: a
      character(len=34*17) :: buf
      integer :: i
      buf = hex64(a%val)
      do i = 1, 33
         buf = trim(buf)//' '//hex64(a%d1Array(i))
      end do
   end function pack_adr

   pure real(dp) function g_det(i)
      integer, intent(in) :: i
      g_det = dble(mod(37*i + 11, 101))/101.0_dp - 0.5_dp
   end function g_det
end module num_r2_support


module num_r2_acc_sum
   use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, &
      ieee_positive_inf, ieee_negative_inf
   use const_def, only: qp
   use accurate_sum
   use num_r2_support
   implicit none
contains
   subroutine run_acc_sum(u, rc)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      type(accurate_real) :: a1, a2, r
      real(qp) :: q1, q2, qn, qp_inf, qp_ninf, qp_nan, qp_neg0
      integer :: i

      q1 = 1.0_qp; q2 = -2.5_qp; qp_neg0 = -0.0_qp
      call emit_row(u, rc, 'QUAD_SELF', 'endian', &
         hex128(q1)//' '//hex128(q2)//' '//hex128(0.0_qp)//' '//hex128(qp_neg0))

      qp_inf = ieee_value(0.0_qp, ieee_positive_inf)
      qp_ninf = ieee_value(0.0_qp, ieee_negative_inf)
      qp_nan = ieee_value(0.0_qp, ieee_quiet_nan)

      do i = 1, 5
         if (i == 1) then
            a1 = accurate_real(1.0_qp, 1.0e-33_qp)
            a2 = accurate_real(-1.0_qp, 2.5e-33_qp)
            qn = 1.0e-35_qp
         else if (i == 2) then
            a1 = accurate_real(1.0e-33_qp, 1.0_qp)
            a2 = accurate_real(3.5_qp, -0.25_qp)
            qn = -3.5_qp
         else if (i == 3) then
            a1 = accurate_real(0.0_qp, -0.0_qp)
            a2 = accurate_real(-0.0_qp, 0.0_qp)
            qn = -0.0_qp
         else if (i == 4) then
            a1 = accurate_real(qp_inf, -1.0_qp)
            a2 = accurate_real(2.0_qp, qp_ninf)
            qn = qp_nan
         else
            a1 = accurate_real(qp_nan, 1.0_qp)
            a2 = accurate_real(3.0_qp, 4.0_qp)
            qn = 0.5_qp
         end if

         r = qn
         q1 = a1
         q2 = a1%value()
         call emit_row(u, rc, 'ACC_SUM', 'base_'//char(48 + i), &
            hex128(a1%sum)//' '//hex128(a1%compensator)//' '//hex128(a2%sum)//' '// &
            hex128(a2%compensator)//' '//hex128(qn)//' '// &
            hex128(r%sum)//' '//hex128(r%compensator)//' '//hex128(q1)//' '//hex128(q2))

         q1 = a1%sum; q2 = a1%compensator
         call neumaier_sum(q1, q2, qn)
         call emit_row(u, rc, 'ACC_SUM', 'neumaier_'//char(48 + i), &
            hex128(a1%sum)//' '//hex128(a1%compensator)//' '//hex128(qn)//' '// &
            hex128(q1)//' '//hex128(q2))

         r = a1 + a2
         call emit_row(u, rc, 'ACC_SUM', 'add_aa_'//char(48 + i), &
            hex128(a1%sum)//' '//hex128(a1%compensator)//' '//hex128(a2%sum)//' '// &
            hex128(a2%compensator)//' '//hex128(r%sum)//' '//hex128(r%compensator))
         r = a1 + qn
         call emit_row(u, rc, 'ACC_SUM', 'add_aq_'//char(48 + i), &
            hex128(a1%sum)//' '//hex128(a1%compensator)//' '//hex128(qn)//' '// &
            hex128(r%sum)//' '//hex128(r%compensator))
         r = qn + a1
         call emit_row(u, rc, 'ACC_SUM', 'add_qa_'//char(48 + i), &
            hex128(a1%sum)//' '//hex128(a1%compensator)//' '//hex128(qn)//' '// &
            hex128(r%sum)//' '//hex128(r%compensator))

         r = a1 - a2
         call emit_row(u, rc, 'ACC_SUM', 'sub_aa_'//char(48 + i), &
            hex128(a1%sum)//' '//hex128(a1%compensator)//' '//hex128(a2%sum)//' '// &
            hex128(a2%compensator)//' '//hex128(r%sum)//' '//hex128(r%compensator))
         r = a1 - qn
         call emit_row(u, rc, 'ACC_SUM', 'sub_aq_'//char(48 + i), &
            hex128(a1%sum)//' '//hex128(a1%compensator)//' '//hex128(qn)//' '// &
            hex128(r%sum)//' '//hex128(r%compensator))
         r = qn - a1
         call emit_row(u, rc, 'ACC_SUM', 'sub_qa_'//char(48 + i), &
            hex128(a1%sum)//' '//hex128(a1%compensator)//' '//hex128(qn)//' '// &
            hex128(r%sum)//' '//hex128(r%compensator))

         r = a1 * a2
         call emit_row(u, rc, 'ACC_SUM', 'mul_aa_'//char(48 + i), &
            hex128(a1%sum)//' '//hex128(a1%compensator)//' '//hex128(a2%sum)//' '// &
            hex128(a2%compensator)//' '//hex128(r%sum)//' '//hex128(r%compensator))
         r = a1 * qn
         call emit_row(u, rc, 'ACC_SUM', 'mul_aq_'//char(48 + i), &
            hex128(a1%sum)//' '//hex128(a1%compensator)//' '//hex128(qn)//' '// &
            hex128(r%sum)//' '//hex128(r%compensator))
         r = qn * a1
         call emit_row(u, rc, 'ACC_SUM', 'mul_qa_'//char(48 + i), &
            hex128(a1%sum)//' '//hex128(a1%compensator)//' '//hex128(qn)//' '// &
            hex128(r%sum)//' '//hex128(r%compensator))

         r = a1 / a2
         call emit_row(u, rc, 'ACC_SUM', 'div_aa_'//char(48 + i), &
            hex128(a1%sum)//' '//hex128(a1%compensator)//' '//hex128(a2%sum)//' '// &
            hex128(a2%compensator)//' '//hex128(r%sum)//' '//hex128(r%compensator))
         r = a1 / qn
         call emit_row(u, rc, 'ACC_SUM', 'div_aq_'//char(48 + i), &
            hex128(a1%sum)//' '//hex128(a1%compensator)//' '//hex128(qn)//' '// &
            hex128(r%sum)//' '//hex128(r%compensator))
         r = qn / a1
         call emit_row(u, rc, 'ACC_SUM', 'div_qa_'//char(48 + i), &
            hex128(a1%sum)//' '//hex128(a1%compensator)//' '//hex128(qn)//' '// &
            hex128(r%sum)//' '//hex128(r%compensator))

         call emit_row(u, rc, 'ACC_SUM', 'cmp_flags_'//char(48 + i), &
            hex128(a1%sum)//' '//hex128(a1%compensator)//' '//hex128(qn)//' '// &
            merge('1', '0', a1 < qn)//' '//merge('1', '0', qn < a1)//' '// &
            merge('1', '0', a1 > qn)//' '//merge('1', '0', qn > a1))
      end do
   end subroutine run_acc_sum
end module num_r2_acc_sum


module num_r2_acc_adr
   use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, ieee_positive_inf
   use const_def, only: dp
   use auto_diff, only: auto_diff_real_star_order1, assignment(=)
   use accurate_sum_auto_diff_star_order1
   use num_r2_support
   implicit none
contains
   subroutine run_acc_adr(u, rc)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      type(auto_diff_real_star_order1) :: d1, d2, d3, d4, dv
      type(accurate_auto_diff_real_star_order1) :: a1, a2, r
      real(dp) :: rdp
      integer :: i, k
      character(len=1) :: c1, c2, c3, c4

      do i = 1, 4
         d1 = 0.0_dp; d2 = 0.0_dp; d3 = 0.0_dp; d4 = 0.0_dp
         if (i == 1) then
            d1%val = 1.0_dp; d2%val = 1.0e-16_dp
            d3%val = -1.0_dp; d4%val = 2.5e-16_dp
            rdp = 3.25_dp
         else if (i == 2) then
            d1%val = 1.0e-15_dp; d2%val = 2.0_dp
            d3%val = -2.0_dp; d4%val = 0.125_dp
            rdp = -0.5_dp
         else if (i == 3) then
            d1%val = -0.0_dp; d2%val = 0.0_dp
            d3%val = -0.0_dp; d4%val = 0.0_dp
            rdp = -0.0_dp
         else
            d1%val = ieee_value(0.0_dp, ieee_quiet_nan); d2%val = 1.0_dp
            d3%val = ieee_value(0.0_dp, ieee_positive_inf); d4%val = -1.0_dp
            rdp = 2.0_dp
         end if
         do k = 1, 33
            d1%d1Array(k) = 0.1_dp*dble(k)*g_det(k + 3*i)
            d2%d1Array(k) = 1.0e-15_dp*g_det(k + 17*i)
            d3%d1Array(k) = -0.1_dp*dble(k)*g_det(k + 3*i) + 1.0e-14_dp
            d4%d1Array(k) = 0.25_dp*g_det(k + 31*i)
         end do
         a1%sum = d1; a1%compensator = d2
         a2%sum = d3; a2%compensator = d4

         r = d3
         dv = a1
         call emit_row(u, rc, 'ACC_ADR', 'in_set_val_'//char(48 + i), &
            trim(pack_adr(d1))//' '//trim(pack_adr(d2))//' '//trim(pack_adr(d3))//' '// &
            trim(pack_adr(d4))//' '//hex64(rdp)//' '// &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator))//' '// &
            trim(pack_adr(dv))//' '//trim(pack_adr(a1%value())))

         d1 = a1%sum; d2 = a1%compensator
         call neumaier_sum(d1, d2, d3)
         call emit_row(u, rc, 'ACC_ADR', 'neumaier_'//char(48 + i), &
            trim(pack_adr(d1))//' '//trim(pack_adr(d2)))

         r = a1 + a2
         call emit_row(u, rc, 'ACC_ADR', 'add_aa_'//char(48 + i), &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator)))
         r = a1 + d3
         call emit_row(u, rc, 'ACC_ADR', 'add_ad_'//char(48 + i), &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator)))
         r = d3 + a1
         call emit_row(u, rc, 'ACC_ADR', 'add_da_'//char(48 + i), &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator)))

         r = a1 - a2
         call emit_row(u, rc, 'ACC_ADR', 'sub_aa_'//char(48 + i), &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator)))
         r = a1 - d3
         call emit_row(u, rc, 'ACC_ADR', 'sub_ad_'//char(48 + i), &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator)))
         r = d3 - a1
         call emit_row(u, rc, 'ACC_ADR', 'sub_da_'//char(48 + i), &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator)))

         r = a1 * a2
         call emit_row(u, rc, 'ACC_ADR', 'mul_aa_'//char(48 + i), &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator)))
         r = a1 * d3
         call emit_row(u, rc, 'ACC_ADR', 'mul_ad_'//char(48 + i), &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator)))
         r = d3 * a1
         call emit_row(u, rc, 'ACC_ADR', 'mul_da_'//char(48 + i), &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator)))
         r = a1 * rdp
         call emit_row(u, rc, 'ACC_ADR', 'mul_ar_'//char(48 + i), &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator)))
         r = rdp * a1
         call emit_row(u, rc, 'ACC_ADR', 'mul_ra_'//char(48 + i), &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator)))

         r = a1 / a2
         call emit_row(u, rc, 'ACC_ADR', 'div_aa_'//char(48 + i), &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator)))
         r = a1 / d3
         call emit_row(u, rc, 'ACC_ADR', 'div_ad_'//char(48 + i), &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator)))
         r = d3 / a1
         call emit_row(u, rc, 'ACC_ADR', 'div_da_'//char(48 + i), &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator)))
         r = a1 / rdp
         call emit_row(u, rc, 'ACC_ADR', 'div_ar_'//char(48 + i), &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator)))
         r = rdp / a1
         call emit_row(u, rc, 'ACC_ADR', 'div_ra_'//char(48 + i), &
            trim(pack_adr(r%sum))//' '//trim(pack_adr(r%compensator)))

         c1 = merge('1', '0', a1 < d3)
         c2 = merge('1', '0', d3 < a1)
         c3 = merge('1', '0', a1 > d3)
         c4 = merge('1', '0', d3 > a1)
         call emit_row(u, rc, 'ACC_ADR', 'cmp_'//char(48 + i), &
            c1//' '//c2//' '//c3//' '//c4)
      end do
   end subroutine run_acc_adr
end module num_r2_acc_adr


module num_r2_callbacks
   use const_def, only: dp
   use math_lib
   use mtx_def, only: compressed_row_sparse, compressed_column_sparse
   use num_def
   use num_lib, only: default_size_equ, default_sizeB
   implicit none
   integer :: g_solout_count = 0
   real(dp) :: g_solout_last_y(8) = 0.0_dp
   real(dp) :: g_solout_interp = 0.0_dp
contains

   subroutine dummy_dfx(n, x, y, fx, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: n, lrpar, lipar
      real(dp), intent(in) :: x, y(:)
      real(dp), intent(inout) :: fx(:)
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      integer, intent(out) :: ierr
      ierr = 0; fx(1:n) = 0.0_dp
   end subroutine dummy_dfx

   subroutine dummy_solout(nr, xold, x, n, y, rwork, iwork, interp_y, lrpar, rpar, lipar, ipar, irtrn)
      integer, intent(in) :: nr, n, lrpar, lipar
      real(dp), intent(in) :: xold, x
      real(dp), intent(inout) :: y(:)
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      real(dp), intent(inout), target :: rwork(*)
      integer, intent(inout), target :: iwork(*)
      interface
         include 'num_interp_y.dek'
      end interface
      integer, intent(out) :: irtrn
      irtrn = 0
   end subroutine dummy_solout

   real(dp) function int_poly(x, args, ierr)
      real(dp), intent(in) :: x
      real(dp), intent(in) :: args(:)
      integer, intent(inout) :: ierr
      integer :: mode
      mode = int(args(1))
      ierr = 0
      if (mode == 1) then
         int_poly = args(2)*x*x*x + args(3)*x + args(4)
      else if (mode == 2) then
         int_poly = sin(args(2)*x) + 0.25_dp*x*x
      else if (mode == 3) then
         int_poly = x*x*x - 0.5_dp*x
      else if (mode == 4) then
         int_poly = args(2)
      else
         int_poly = 0.0_dp
         ierr = -3
      end if
   end function int_poly

   real(dp) function root_fn(x, dfdx, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: lrpar, lipar
      real(dp), intent(in) :: x
      real(dp), intent(out) :: dfdx
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      integer, intent(out) :: ierr
      integer :: mode
      ierr = 0
      mode = ipar(1)
      if (mode == 1) then
         root_fn = x*x - rpar(1)
         dfdx = 2.0_dp*x
      else if (mode == 2) then
         root_fn = x*x*x - 2.0_dp*x - rpar(1)
         dfdx = 0.0_dp
      else if (mode == 3) then
         root_fn = exp(x) - rpar(1)
         dfdx = exp(x)
      else
         root_fn = x*x - 2.0_dp
         dfdx = 2.0_dp*x
         if (abs(x) > rpar(2)) ierr = -7
      end if
   end function root_fn

   real(dp) function fake_interp_y(i, s, rwork_y, iwork_y, ierr)
      integer, intent(in) :: i
      real(dp), intent(in) :: s
      real(dp), intent(inout), target :: rwork_y(*)
      integer, intent(inout), target :: iwork_y(*)
      integer, intent(out) :: ierr
      integer :: mode
      ierr = 0
      mode = iwork_y(1)
      if (mode == 1) then
         if (i == 1) then
            fake_interp_y = rwork_y(1) + rwork_y(2)*s + rwork_y(3)*s*s
         else if (i == 2) then
            fake_interp_y = rwork_y(4) + rwork_y(5)*s
         else
            fake_interp_y = 0.0_dp
            ierr = -1
         end if
      else if (mode == 2) then
         fake_interp_y = rwork_y(1)*exp(rwork_y(2)*s) - rwork_y(3)
      else
         fake_interp_y = 0.0_dp
         ierr = -2
      end if
   end function fake_interp_y

   real(dp) function solout_root_fn(x, dfdx, rwork_y, iwork_y, interp_y, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: lrpar, lipar
      real(dp), intent(in) :: x
      real(dp), intent(out) :: dfdx
      real(dp), intent(inout), target :: rwork_y(*)
      integer, intent(inout), target :: iwork_y(*)
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      interface
         include 'num_interp_y.dek'
      end interface
      integer, intent(out) :: ierr
      real(dp) :: v
      v = interp_y(ipar(2), x, rwork_y, iwork_y, ierr)
      if (ierr /= 0) then
         solout_root_fn = 0.0_dp
         dfdx = 0.0_dp
         return
      end if
      solout_root_fn = v - rpar(1)
      if (ipar(1) == 1) then
         dfdx = rpar(2) + 2.0_dp*rpar(3)*x
      else
         dfdx = 0.0_dp
      end if
   end function solout_root_fn

   subroutine ode_fcn(n, x, h, y, f, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: n, lrpar, lipar
      real(dp), intent(in) :: x, h
      real(dp), intent(inout) :: y(:)
      real(dp), intent(inout) :: f(:)
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      integer, intent(out) :: ierr
      integer :: mode, i
      real(dp) :: mu
      ierr = 0
      mode = ipar(1)
      if (mode == 1) then
         f(1) = -rpar(1)*y(1) + rpar(2)*cos(x)
      else if (mode == 2) then
         mu = rpar(1)
         f(1) = y(2)
         f(2) = ((1.0_dp - y(1)*y(1))*y(2) - y(1))/mu
      else if (mode == 3) then
         f(1) = -2.0_dp*y(1) + 0.5_dp*y(2) + 0.1_dp*sin(x)
         f(2) = 0.5_dp*y(1) - 3.0_dp*y(2) + 0.5_dp*y(3)
         f(3) = 0.5_dp*y(2) - 1.5_dp*y(3) + 0.05_dp*y(1)*y(1)
      else if (mode == 4) then
         do i = 1, n
            f(i) = 0.0_dp
         end do
         ierr = -1
      else if (mode == 6) then
         f(1) = -y(1) + 0.2_dp*y(2)
         f(2) = 0.3_dp*y(1) - 2.0_dp*y(2) + 0.1_dp*y(3)
         f(3) = 0.1_dp*y(2) - 1.5_dp*y(3) + 0.25_dp*y(4)
         f(4) = 0.2_dp*y(3) - 0.8_dp*y(4)
      else
         f(1) = y(2)
         f(2) = -rpar(1)*y(1) - rpar(2)*y(2)
      end if
   end subroutine ode_fcn

   subroutine ode_jac(n, x, h, y, f, dfdy, ldfy, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: n, ldfy, lrpar, lipar
      real(dp), intent(in) :: x, h
      real(dp), intent(inout) :: y(:)
      real(dp), intent(inout) :: f(:)
      real(dp), intent(inout) :: dfdy(:,:)
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      integer, intent(out) :: ierr
      integer :: mode, i, j
      real(dp) :: muv
      call ode_fcn(n, x, h, y, f, lrpar, rpar, lipar, ipar, ierr)
      if (ierr /= 0) return
      mode = ipar(1)
      dfdy(:, 1:n) = 0.0_dp
      if (mode == 1) then
         dfdy(1, 1) = -rpar(1)
      else if (mode == 2) then
         muv = rpar(1)
         dfdy(1, 1) = 0.0_dp
         dfdy(1, 2) = 1.0_dp
         dfdy(2, 1) = (-2.0_dp*y(1)*y(2) - 1.0_dp)/muv
         dfdy(2, 2) = (1.0_dp - y(1)*y(1))/muv
      else if (mode == 6 .and. ipar(2) == 1) then
         dfdy(2, 1) = -1.0_dp;  dfdy(3, 1) = 0.3_dp
         dfdy(1, 2) = 0.2_dp;   dfdy(2, 2) = -2.0_dp; dfdy(3, 2) = 0.1_dp
         dfdy(1, 3) = 0.1_dp;   dfdy(2, 3) = -1.5_dp; dfdy(3, 3) = 0.2_dp
         dfdy(1, 4) = 0.25_dp;  dfdy(2, 4) = -0.8_dp
      else if (mode == 6) then
         dfdy(1, 1) = -1.0_dp; dfdy(1, 2) = 0.2_dp
         dfdy(2, 1) = 0.3_dp;  dfdy(2, 2) = -2.0_dp; dfdy(2, 3) = 0.1_dp
         dfdy(3, 2) = 0.1_dp;  dfdy(3, 3) = -1.5_dp; dfdy(3, 4) = 0.25_dp
         dfdy(4, 3) = 0.2_dp;  dfdy(4, 4) = -0.8_dp
      else
         do j = 1, n
            do i = 1, n
               dfdy(i, j) = 0.0_dp
            end do
         end do
      end if
   end subroutine ode_jac

   subroutine ode_sjac(n, x, h, y, f, nzmax, ia, ja, values, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: n, nzmax, lrpar, lipar
      real(dp), intent(in) :: x, h
      real(dp), intent(inout) :: y(:)
      real(dp), intent(inout) :: f(:)
      integer, intent(inout) :: ia(:)
      integer, intent(inout) :: ja(:)
      real(dp), intent(inout) :: values(:)
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      integer, intent(out) :: ierr
      integer :: i
      real(dp) :: muv
      call ode_fcn(n, x, h, y, f, lrpar, rpar, lipar, ipar, ierr)
      if (ierr /= 0) return
      muv = rpar(1)
      if (ipar(3) == compressed_row_sparse) then
         ia(1) = 1; ia(2) = 3; ia(3) = 5
         ja(1) = 1; values(1) = 0.0_dp
         ja(2) = 2; values(2) = 1.0_dp
         ja(3) = 1; values(3) = (-2.0_dp*y(1)*y(2) - 1.0_dp)/muv
         ja(4) = 2; values(4) = (1.0_dp - y(1)*y(1))/muv
      else
         ia(1) = 1; ia(2) = 3; ia(3) = 5
         ja(1) = 1; values(1) = 0.0_dp
         ja(2) = 2; values(2) = (-2.0_dp*y(1)*y(2) - 1.0_dp)/muv
         ja(3) = 1; values(3) = 1.0_dp
         ja(4) = 2; values(4) = (1.0_dp - y(1)*y(1))/muv
      end if
   end subroutine ode_sjac

   subroutine ode_dfx(n, x, y, fx, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: n, lrpar, lipar
      real(dp), intent(in) :: x, y(:)
      real(dp), intent(inout) :: fx(:)
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      integer, intent(out) :: ierr
      ierr = 0
      if (ipar(1) == 1) then
         fx(1) = -rpar(2)*sin(x)
      else if (ipar(1) == 3) then
         fx(1) = 0.1_dp*cos(x)
         fx(2) = 0.0_dp
         fx(3) = 0.0_dp
      else
         fx(1:n) = 0.0_dp
      end if
   end subroutine ode_dfx

   subroutine ode_mas(n, am, lmas, lrpar, rpar, lipar, ipar)
      integer, intent(in) :: n, lmas, lrpar, lipar
      real(dp), intent(inout) :: am(:,:)
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      integer :: i
      am(:, 1:n) = 0.0_dp
      if (lmas == 1) then
         do i = 1, n
            am(1, i) = 1.0_dp + 0.1_dp*dble(i)
         end do
      else
         am(1, 1) = 1.5_dp
         if (n >= 2) then
            am(2, 1) = 0.2_dp
            am(1, 2) = -0.1_dp
            am(2, 2) = 2.0_dp
         end if
      end if
   end subroutine ode_mas

   subroutine blk_fcn(n, caller_id, nvar, nz, x, h, y, f, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: n, caller_id, nvar, nz, lrpar, lipar
      real(dp), intent(in) :: x, h
      real(dp), intent(inout), pointer :: y(:)
      real(dp), intent(inout), pointer :: f(:)
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      integer, intent(out) :: ierr
      integer :: k
      ierr = 0
      do k = 1, nz
         f(2*k - 1) = -1.2_dp*y(2*k - 1) + 0.3_dp*y(2*k)
         f(2*k)     = 0.4_dp*y(2*k - 1) - 1.5_dp*y(2*k)
         if (k > 1) f(2*k - 1) = f(2*k - 1) + 0.1_dp*y(2*(k - 1) - 1)
         if (k < nz) f(2*k) = f(2*k) + 0.15_dp*y(2*(k + 1))
      end do
   end subroutine blk_fcn

   subroutine blk_jac(n, caller_id, nvar, nz, x, h, y, f, lblk, dblk, ublk, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: n, caller_id, nvar, nz, lrpar, lipar
      real(dp), intent(in) :: x, h
      real(dp), intent(inout), pointer :: y(:)
      real(dp), intent(inout), pointer :: f(:)
      real(dp), dimension(:), pointer, intent(inout) :: lblk, dblk, ublk
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      integer, intent(out) :: ierr
      integer :: k, base
      call blk_fcn(n, caller_id, nvar, nz, x, h, y, f, lrpar, rpar, lipar, ipar, ierr)
      if (ierr /= 0) return
      lblk = 0.0_dp; dblk = 0.0_dp; ublk = 0.0_dp
      do k = 1, nz
         base = nvar*nvar*(k - 1)
         dblk(base + 1) = -1.2_dp
         dblk(base + 2) = 0.4_dp
         dblk(base + 3) = 0.3_dp
         dblk(base + 4) = -1.5_dp
         if (k > 1) lblk(base + 1) = 0.1_dp
         if (k < nz) ublk(base + 4) = 0.15_dp
      end do
   end subroutine blk_jac

   subroutine solout_dopri5(nr, xold, x, n, y, rwork_y, iwork_y, interp_y, lrpar, rpar, lipar, ipar, irtrn)
      integer, intent(in) :: nr, n, lrpar, lipar
      real(dp), intent(in) :: xold, x
      real(dp), intent(inout) :: y(:)
      real(dp), intent(inout), target :: rwork_y(*)
      integer, intent(inout), target :: iwork_y(*)
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      interface
         include 'num_interp_y.dek'
      end interface
      integer, intent(out) :: irtrn
      integer :: ie
      irtrn = 0
      g_solout_count = g_solout_count + 1
      g_solout_last_y(1:n) = y(1:n)
      if (nr > 1) then
         g_solout_interp = interp_y(1, 0.5_dp*(xold + x), rwork_y, iwork_y, ie)
      else
         g_solout_interp = y(1)
      end if
      if (ipar(4) > 0 .and. nr >= ipar(4)) then
         irtrn = -1
      else if (ipar(4) == -2 .and. nr == 2) then
         y(1) = y(1)*0.99_dp
         irtrn = 2
      end if
   end subroutine solout_dopri5

   subroutine mock_decsol(iop, n, ndim, a, ml, mu, b, ip, lrd, rpar_decsol, lid, ipar_decsol, ier)
      integer, intent(in) :: iop, n, ndim, lrd, lid, ml, mu
      integer, intent(inout), pointer :: ip(:)
      real(dp), intent(inout), pointer :: a(:)
      real(dp), intent(inout), pointer :: b(:)
      real(dp), intent(inout), pointer :: rpar_decsol(:)
      integer, intent(inout), pointer :: ipar_decsol(:)
      integer, intent(out) :: ier
      integer :: i, j, k, p_row, diag_row
      real(dp) :: piv, mult, tmp
      ier = 0
      if (iop == 2) return
      if (ml == n) then
         if (iop == 0) then
            do k = 1, n
               ip(k) = k
            end do
            do k = 1, n - 1
               p_row = k
               piv = abs(a(k + (k - 1)*ndim))
               do i = k + 1, n
                  if (abs(a(i + (k - 1)*ndim)) > piv) then
                     piv = abs(a(i + (k - 1)*ndim))
                     p_row = i
                  end if
               end do
               ip(k) = p_row
               if (p_row /= k) then
                  do j = k, n
                     tmp = a(k + (j - 1)*ndim)
                     a(k + (j - 1)*ndim) = a(p_row + (j - 1)*ndim)
                     a(p_row + (j - 1)*ndim) = tmp
                  end do
               end if
               piv = a(k + (k - 1)*ndim)
               if (piv == 0.0_dp) then
                  ier = k
                  return
               end if
               do i = k + 1, n
                  mult = a(i + (k - 1)*ndim)/piv
                  a(i + (k - 1)*ndim) = mult
                  do j = k + 1, n
                     a(i + (j - 1)*ndim) = a(i + (j - 1)*ndim) - mult*a(k + (j - 1)*ndim)
                  end do
               end do
            end do
            if (a(n + (n - 1)*ndim) == 0.0_dp) ier = n
         else if (iop == 1) then
            do k = 1, n - 1
               p_row = ip(k)
               if (p_row /= k) then
                  tmp = b(k); b(k) = b(p_row); b(p_row) = tmp
               end if
               do i = k + 1, n
                  b(i) = b(i) - a(i + (k - 1)*ndim)*b(k)
               end do
            end do
            do i = n, 1, -1
               tmp = b(i)
               do j = i + 1, n
                  tmp = tmp - a(i + (j - 1)*ndim)*b(j)
               end do
               b(i) = tmp/a(i + (i - 1)*ndim)
            end do
         end if
      else
         diag_row = ml + mu + 1
         if (iop == 0) then
            ip(1:n) = 0
            do k = 1, n - 1
               piv = a(diag_row + (k - 1)*ndim)
               if (piv == 0.0_dp) then
                  ier = k
                  return
               end if
               do i = k + 1, min(n, k + ml)
                  mult = a(diag_row + i - k + (k - 1)*ndim)/piv
                  a(diag_row + i - k + (k - 1)*ndim) = mult
                  do j = k + 1, min(n, k + mu)
                     a(diag_row + i - j + (j - 1)*ndim) = &
                        a(diag_row + i - j + (j - 1)*ndim) - mult*a(diag_row + k - j + (j - 1)*ndim)
                  end do
               end do
            end do
         else if (iop == 1) then
            do k = 1, n - 1
               do i = k + 1, min(n, k + ml)
                  b(i) = b(i) - a(diag_row + i - k + (k - 1)*ndim)*b(k)
               end do
            end do
            do i = n, 1, -1
               tmp = b(i)
               do j = i + 1, min(n, i + mu)
                  tmp = tmp - a(diag_row + i - j + (j - 1)*ndim)*b(j)
               end do
               b(i) = tmp/a(diag_row + (i - 1)*ndim)
            end do
         end if
      end if
   end subroutine mock_decsol

   subroutine mock_decsols(iop, n, nzmax, ia, ja, sa, b, lrd, rpar_decsol, lid, ipar_decsol, ierr)
      integer, intent(in) :: iop, n, nzmax, lrd, lid
      integer, intent(inout) :: ia(:)
      integer, intent(inout) :: ja(:)
      real(dp), intent(inout) :: sa(:)
      real(dp), intent(inout) :: b(:)
      real(dp), intent(inout), pointer :: rpar_decsol(:)
      integer, intent(inout), pointer :: ipar_decsol(:)
      integer, intent(out) :: ierr
      real(dp) :: m(4), rhs(2), det
      integer :: col, k, i
      ierr = 0
      if (iop == 2) return
      if (n == 2 .and. nzmax == 4) then
         m = 0.0_dp
         if (ipar_decsol(1) == compressed_row_sparse) then
            do i = 1, 2
               do k = ia(i), ia(i + 1) - 1
                  m(i + (ja(k) - 1)*2) = sa(k)
               end do
            end do
         else
            do col = 1, 2
               do k = ia(col), ia(col + 1) - 1
                  m(ja(k) + (col - 1)*2) = sa(k)
               end do
            end do
         end if
         if (iop == 0) then
            det = m(1)*m(4) - m(2)*m(3)
            rpar_decsol(1:4) = m
            rpar_decsol(5) = det
            if (det == 0.0_dp) ierr = 1
         else if (iop == 1) then
            rhs(1:2) = b(1:2)
            det = rpar_decsol(5)
            b(1) = (rhs(1)*rpar_decsol(4) - rhs(2)*rpar_decsol(3))/det
            b(2) = (rpar_decsol(1)*rhs(2) - rpar_decsol(2)*rhs(1))/det
         end if
      else
         if (iop == 0) then
            do i = 1, n
               rpar_decsol(i) = 0.0_dp
               do k = ia(i), ia(i + 1) - 1
                  if (ja(k) == i) then
                     rpar_decsol(i) = sa(k)
                     exit
                  end if
               end do
            end do
         else if (iop == 1) then
            do i = 1, n
               b(i) = b(i)/rpar_decsol(i)
            end do
         end if
      end if
   end subroutine mock_decsols

   subroutine mock_decsolc(iop, n, ndim, ar, ai, ml, mu, br, bi, ip, lcd, cpar_decsol, lrd, rpar_decsol, lid, ipar_decsol, ier)
      integer, intent(in) :: iop, n, ndim, lcd, lrd, lid, ml, mu
      integer, intent(inout) :: ip(n)
      real(dp), intent(inout) :: ar(ndim, n), ai(ndim, n), br(n), bi(n)
      complex(dp), intent(inout), pointer :: cpar_decsol(:)
      real(dp), intent(inout), pointer :: rpar_decsol(:)
      integer, intent(inout), pointer :: ipar_decsol(:)
      integer, intent(out) :: ier
      integer :: i, j, k, dr
      real(dp) :: pr, pi, den, mr, mi, tr, ti
      ier = 0
      if (iop == 2) return
      dr = ml + mu + 1
      if (ml == n) then
         if (iop == 0) then
            do k = 1, n
               ip(k) = k
               pr = ar(k, k); pi = ai(k, k)
               den = pr*pr + pi*pi
               if (den == 0.0_dp) then; ier = k; return; end if
               do i = k + 1, n
                  mr = (ar(i, k)*pr + ai(i, k)*pi)/den
                  mi = (ai(i, k)*pr - ar(i, k)*pi)/den
                  ar(i, k) = mr; ai(i, k) = mi
                  do j = k + 1, n
                     tr = mr*ar(k, j) - mi*ai(k, j)
                     ti = mr*ai(k, j) + mi*ar(k, j)
                     ar(i, j) = ar(i, j) - tr
                     ai(i, j) = ai(i, j) - ti
                  end do
               end do
            end do
         else if (iop == 1) then
            do k = 1, n - 1
               do i = k + 1, n
                  tr = ar(i, k)*br(k) - ai(i, k)*bi(k)
                  ti = ar(i, k)*bi(k) + ai(i, k)*br(k)
                  br(i) = br(i) - tr; bi(i) = bi(i) - ti
               end do
            end do
            do i = n, 1, -1
               tr = br(i); ti = bi(i)
               do j = i + 1, n
                  tr = tr - (ar(i, j)*br(j) - ai(i, j)*bi(j))
                  ti = ti - (ar(i, j)*bi(j) + ai(i, j)*br(j))
               end do
               pr = ar(i, i); pi = ai(i, i)
               den = pr*pr + pi*pi
               br(i) = (tr*pr + ti*pi)/den
               bi(i) = (ti*pr - tr*pi)/den
            end do
         end if
      else
         if (iop == 0) then
            do k = 1, n - 1
               pr = ar(dr, k); pi = ai(dr, k)
               den = pr*pr + pi*pi
               if (den == 0.0_dp) then; ier = k; return; end if
               do i = k + 1, min(n, k + ml)
                  mr = (ar(dr + i - k, k)*pr + ai(dr + i - k, k)*pi)/den
                  mi = (ai(dr + i - k, k)*pr - ar(dr + i - k, k)*pi)/den
                  ar(dr + i - k, k) = mr; ai(dr + i - k, k) = mi
                  do j = k + 1, min(n, k + mu)
                     tr = mr*ar(dr + k - j, j) - mi*ai(dr + k - j, j)
                     ti = mr*ai(dr + k - j, j) + mi*ar(dr + k - j, j)
                     ar(dr + i - j, j) = ar(dr + i - j, j) - tr
                     ai(dr + i - j, j) = ai(dr + i - j, j) - ti
                  end do
               end do
            end do
         else if (iop == 1) then
            do k = 1, n - 1
               do i = k + 1, min(n, k + ml)
                  tr = ar(dr + i - k, k)*br(k) - ai(dr + i - k, k)*bi(k)
                  ti = ar(dr + i - k, k)*bi(k) + ai(dr + i - k, k)*br(k)
                  br(i) = br(i) - tr; bi(i) = bi(i) - ti
               end do
            end do
            do i = n, 1, -1
               tr = br(i); ti = bi(i)
               do j = i + 1, min(n, i + mu)
                  tr = tr - (ar(dr + i - j, j)*br(j) - ai(dr + i - j, j)*bi(j))
                  ti = ti - (ar(dr + i - j, j)*bi(j) + ai(dr + i - j, j)*br(j))
               end do
               pr = ar(dr, i); pi = ai(dr, i)
               den = pr*pr + pi*pi
               br(i) = (tr*pr + ti*pi)/den
               bi(i) = (ti*pr - tr*pi)/den
            end do
         end if
      end if
   end subroutine mock_decsolc

   subroutine mock_decsolcs_safe(iop, n, nzmax, ia, ja, sar, sai, br, bi, lcd, cpar_decsol, lrd, rpar_decsol, lid, ipar_decsol, ierr)
      integer, intent(in) :: iop, n, nzmax, lcd, lrd, lid
      integer, intent(inout) :: ia(n + 1), ja(nzmax)
      real(dp), intent(inout) :: sar(nzmax), sai(nzmax), br(n), bi(n)
      complex(dp), intent(inout), pointer :: cpar_decsol(:)
      real(dp), intent(inout), pointer :: rpar_decsol(:)
      integer, intent(inout), pointer :: ipar_decsol(:)
      integer, intent(out) :: ierr
      integer :: i, k
      real(dp) :: den, pr, pi, xr, xi
      ierr = 0
      if (iop == 2) return
      if (iop == 0) then
         do i = 1, n
            rpar_decsol(2*i - 1) = 0.0_dp
            rpar_decsol(2*i) = 0.0_dp
            do k = ia(i), ia(i + 1) - 1
               if (ja(k) == i) then
                  rpar_decsol(2*i - 1) = sar(k)
                  rpar_decsol(2*i) = sai(k)
                  exit
               end if
            end do
         end do
      else if (iop == 1) then
         do i = 1, n
            pr = rpar_decsol(2*i - 1)
            pi = rpar_decsol(2*i)
            den = pr*pr + pi*pi
            if (den == 0.0_dp) then; ierr = i; return; end if
            xr = (br(i)*pr + bi(i)*pi)/den
            xi = (bi(i)*pr - br(i)*pi)/den
            br(i) = xr
            bi(i) = xi
         end do
      end if
   end subroutine mock_decsolcs_safe

   subroutine mock_decsolblk(iop, caller_id, nvar, nz, lblk, dblk, ublk, brhs, ipiv, lrd, rpar_decsol, lid, ipar_decsol, ierr)
      integer, intent(in) :: caller_id, nvar, nz, iop, lrd, lid
      integer, pointer, intent(inout) :: ipiv(:)
      real(dp), dimension(:), pointer, intent(inout) :: lblk, dblk, ublk
      real(dp), pointer, intent(inout) :: brhs(:)
      real(dp), pointer, intent(inout) :: rpar_decsol(:)
      integer, pointer, intent(inout) :: ipar_decsol(:)
      integer, intent(out) :: ierr
      integer :: n, i, j, k, z, off_i
      real(dp), allocatable :: a(:,:), x(:)
      real(dp) :: piv, mult, tmp
      ierr = 0
      if (iop == 2) return
      n = nvar*nz
      allocate (a(n, n), x(n))
      a = 0.0_dp
      do z = 1, nz
         off_i = nvar*(z - 1)
         do j = 1, nvar
            do i = 1, nvar
               a(off_i + i, off_i + j) = dblk(i + nvar*((j - 1) + nvar*(z - 1)))
               if (z > 1) a(off_i + i, off_i - nvar + j) = lblk(i + nvar*((j - 1) + nvar*(z - 1)))
               if (z < nz) a(off_i + i, off_i + nvar + j) = ublk(i + nvar*((j - 1) + nvar*(z - 1)))
            end do
         end do
      end do
      if (iop == 0) then
         rpar_decsol(1:n*n) = reshape(a, [n*n])
         ipiv(1:n) = 0
         deallocate (a, x)
         return
      end if
      a = reshape(rpar_decsol(1:n*n), [n, n])
      x = brhs(1:n)
      do k = 1, n - 1
         piv = a(k, k)
         if (piv == 0.0_dp) then; ierr = k; deallocate (a, x); return; end if
         do i = k + 1, n
            mult = a(i, k)/piv
            do j = k + 1, n
               a(i, j) = a(i, j) - mult*a(k, j)
            end do
            x(i) = x(i) - mult*x(k)
         end do
      end do
      if (a(n, n) == 0.0_dp) then; ierr = n; deallocate (a, x); return; end if
      do i = n, 1, -1
         tmp = x(i)
         do j = i + 1, n
            tmp = tmp - a(i, j)*x(j)
         end do
         x(i) = tmp/a(i, i)
      end do
      brhs(1:n) = x
      deallocate (a, x)
   end subroutine mock_decsolblk

   subroutine newt_set_primaries(nvar, nz, x, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: nvar, nz, lrpar, lipar
      real(dp), pointer :: x(:,:)
      real(dp), intent(inout) :: rpar(:)
      integer, intent(inout) :: ipar(:)
      integer, intent(out) :: ierr
      ierr = 0
      ipar(3) = ipar(3) + 1
   end subroutine newt_set_primaries

   subroutine newt_set_secondaries(ivar, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: ivar, lrpar, lipar
      real(dp), intent(inout) :: rpar(:)
      integer, intent(inout) :: ipar(:)
      integer, intent(out) :: ierr
      ierr = 0
      ipar(4) = ipar(4) + 1
   end subroutine newt_set_secondaries

   subroutine newt_set_xscale(nvar, nz, xold, xscale, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: nvar, nz, lrpar, lipar
      real(dp), pointer :: xold(:,:), xscale(:,:)
      real(dp), intent(inout) :: rpar(:)
      integer, intent(inout) :: ipar(:)
      integer, intent(out) :: ierr
      integer :: i, k
      ierr = 0
      do k = 1, nz
         do i = 1, nvar
            xscale(i, k) = max(1.0_dp, abs(xold(i, k)))
         end do
      end do
   end subroutine newt_set_xscale

   subroutine newt_eval_equations(iter, nvar, nz, x, xscale, equ, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: iter, nvar, nz, lrpar, lipar
      real(dp), pointer, dimension(:,:) :: x, xscale, equ
      real(dp), intent(inout) :: rpar(:)
      integer, intent(inout) :: ipar(:)
      integer, intent(out) :: ierr
      integer :: k
      ierr = 0
      if (ipar(1) == 1) then
         equ(1, 1) = x(1, 1)*x(1, 1) + x(2, 1)*x(2, 1) - 4.0_dp
         equ(2, 1) = exp(x(1, 1)) - x(2, 1) - 1.0_dp
      else if (ipar(1) == 2) then
         do k = 1, nz
            equ(1, k) = x(1, k)*x(1, k) + 0.1_dp*x(2, k) - rpar(1)
            equ(2, k) = x(2, k) - 0.5_dp*x(1, k) - 0.2_dp
            if (k > 1) equ(1, k) = equ(1, k) - 0.05_dp*x(1, k - 1)
            if (k < nz) equ(2, k) = equ(2, k) - 0.05_dp*x(2, k + 1)
         end do
      else if (ipar(1) == 3) then
         equ(1, 1) = x(1, 1)*x(1, 1)*x(1, 1) - 2.0_dp*x(1, 1) - 5.0_dp
      else
         equ(1, 1) = x(1, 1)*x(1, 1) - 2.0_dp
         equ(2, 1) = x(1, 1) - x(2, 1)
         if (abs(x(1, 1)) > 5.0_dp) ierr = -1
      end if
   end subroutine newt_eval_equations

   subroutine newt_enter_setmatrix(iter, nvar, nz, neqs, x, xold, xscale, xder, &
         need_solver_to_eval_jacobian, ldA, A1, idiag, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: iter, nvar, nz, neqs, ldA, lrpar, lipar
      real(dp), pointer, dimension(:,:) :: x, xold, xscale, xder
      logical, intent(out) :: need_solver_to_eval_jacobian
      real(dp), pointer, dimension(:) :: A1
      integer, intent(inout) :: idiag
      real(dp), intent(inout) :: rpar(:)
      integer, intent(inout) :: ipar(:)
      integer, intent(out) :: ierr
      ierr = 0
      if (ipar(2) == 0) then
         need_solver_to_eval_jacobian = .true.
         xder = 1.0e-7_dp*(xscale + abs(xold))
      else
         need_solver_to_eval_jacobian = .false.
         if (ipar(1) == 1) then
            A1(1) = xscale(1, 1)*(2.0_dp*x(1, 1))
            A1(2) = xscale(1, 1)*exp(x(1, 1))
            A1(1 + ldA) = xscale(2, 1)*(2.0_dp*x(2, 1))
            A1(2 + ldA) = xscale(2, 1)*(-1.0_dp)
         else if (ipar(1) == 2) then
            ! block_tridiag AF1(ldA, neq) = [ublk(nvar, nvar, nz), dblk, lblk]
            block
               integer :: k, nv2, neq_loc
               nv2 = nvar*nvar
               neq_loc = nvar*nz
               A1(1:3*nvar*neq_loc) = 0.0_dp
               do k = 1, nz
                  ! dblk at offset nvar*neq_loc
                  A1(nvar*neq_loc + nv2*(k - 1) + 1) = xscale(1, k)*(2.0_dp*x(1, k))
                  A1(nvar*neq_loc + nv2*(k - 1) + 2) = xscale(1, k)*(-0.5_dp)
                  A1(nvar*neq_loc + nv2*(k - 1) + 3) = xscale(2, k)*(0.1_dp)
                  A1(nvar*neq_loc + nv2*(k - 1) + 4) = xscale(2, k)*(1.0_dp)
                  if (k > 1) then
                     ! lblk(i, j, k): d equ(i, k) / d x(j, k-1) at offset 2*nvar*neq_loc
                     A1(2*nvar*neq_loc + nv2*(k - 1) + 1) = xscale(1, k - 1)*(-0.05_dp)
                  end if
                  if (k < nz) then
                     ! ublk(i, j, k): d equ(i, k) / d x(j, k+1) at offset 0
                     A1(nv2*(k - 1) + 4) = xscale(2, k + 1)*(-0.05_dp)
                  end if
               end do
            end block
         else
            need_solver_to_eval_jacobian = .true.
            xder = 1.0e-7_dp*(xscale + abs(xold))
         end if
      end if
   end subroutine newt_enter_setmatrix

   subroutine newt_exit_setmatrix(iter, nvar, nz, neqs, dx, ldA, A1, idiag, xscale, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: iter, nvar, nz, neqs, ldA, lrpar, lipar
      real(dp), pointer :: dx(:,:), xscale(:,:)
      real(dp), pointer, dimension(:) :: A1
      integer, intent(inout) :: idiag
      real(dp), intent(inout) :: rpar(:)
      integer, intent(inout) :: ipar(:)
      integer, intent(out) :: ierr
      ierr = 0
   end subroutine newt_exit_setmatrix

   subroutine newt_bdomain(iter, nvar, nz, B, x, xscale, correction_factor, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: iter, nvar, nz, lrpar, lipar
      real(dp), pointer, dimension(:,:) :: x, xscale, B
      real(dp), intent(inout) :: correction_factor
      real(dp), intent(inout) :: rpar(:)
      integer, intent(inout) :: ipar(:)
      integer, intent(out) :: ierr
      ierr = 0
      if (ipar(5) == 1 .and. correction_factor > 0.8_dp) then
         correction_factor = 0.8_dp
      end if
   end subroutine newt_bdomain

   subroutine newt_xdomain(iter, nvar, nz, x, dx, xold, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: iter, nvar, nz, lrpar, lipar
      real(dp), pointer, dimension(:,:) :: x, dx, xold
      real(dp), intent(inout) :: rpar(:)
      integer, intent(inout) :: ipar(:)
      integer, intent(out) :: ierr
      ierr = 0
      if (ipar(5) == 2 .and. x(1, 1) > 4.0_dp) then
         x(1, 1) = 4.0_dp
         dx(1, 1) = x(1, 1) - xold(1, 1)
      end if
   end subroutine newt_xdomain

   subroutine newt_inspectB(iter, nvar, nz, x, B, xscale, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: iter, nvar, nz, lrpar, lipar
      real(dp), pointer, dimension(:,:) :: x, B, xscale
      real(dp), intent(inout) :: rpar(:)
      integer, intent(inout) :: ipar(:)
      integer, intent(out) :: ierr
      ierr = 0
      ipar(6) = ipar(6) + 1
   end subroutine newt_inspectB

   subroutine newt_failed_in_setmatrix(j, lrpar, rpar, lipar, ipar, ierr)
      integer, intent(in) :: j, lrpar, lipar
      real(dp), intent(inout) :: rpar(:)
      integer, intent(inout) :: ipar(:)
      integer, intent(out) :: ierr
      ierr = 0
      ipar(7) = ipar(7) + j
   end subroutine newt_failed_in_setmatrix

   integer function newt_force_another(iter, itermin, lrpar, rpar, lipar, ipar)
      integer, intent(in) :: iter, itermin, lrpar, lipar
      real(dp), intent(inout) :: rpar(:)
      integer, intent(inout) :: ipar(:)
      if (iter < itermin) then
         newt_force_another = 1
      else
         newt_force_another = 0
      end if
   end function newt_force_another

   real(dp) function nm_rosen_fcn(n, x, lrpar, rpar, lipar, ipar, op_code, ierr)
      integer, intent(in) :: n, lrpar, lipar, op_code
      real(dp), intent(in) :: x(:)
      integer, intent(inout), pointer :: ipar(:)
      real(dp), intent(inout), pointer :: rpar(:)
      integer, intent(out) :: ierr
      real(dp) :: t1, t2
      ierr = 0
      ipar(1) = ipar(1) + 1
      t1 = x(2) - x(1)*x(1)
      t2 = 1.0_dp - x(1)
      nm_rosen_fcn = 100.0_dp*t1*t1 + t2*t2
   end function nm_rosen_fcn

   subroutine calfun_quad_bound(n, x, f)
      integer, intent(in) :: n
      real(dp), intent(in) :: x(*)
      real(dp), intent(out) :: f
      integer :: i
      real(dp) :: s, d
      s = 0.0_dp
      do i = 1, n
         d = x(i) - 0.1_dp*dble(i)
         s = s + dble(i)*d*d
      end do
      f = s
   end subroutine calfun_quad_bound

   subroutine calfun_rosen_mod(n, x, f)
      integer, intent(in) :: n
      real(dp), intent(in) :: x(*)
      real(dp), intent(out) :: f
      integer :: i
      real(dp) :: t1, t2
      f = 0.0_dp
      do i = 1, n - 1
         t1 = x(i + 1) - x(i)*x(i)
         t2 = 1.0_dp - x(i)
         f = f + 100.0_dp*t1*t1 + t2*t2
      end do
   end subroutine calfun_rosen_mod
end module num_r2_callbacks


module num_r2_drivers
   use, intrinsic :: iso_fortran_env, only: int32, int64
   use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan, &
      ieee_positive_inf, ieee_negative_inf
   use const_def, only: dp, sp, arg_not_provided
   use math_lib
   use mtx_def, only: compressed_row_sparse, compressed_column_sparse, lapack
   use mtx_lib, only: null_decsol, null_decsols, null_decsolblk
   use num_def
   use num_lib
   use mod_qsort, only: sortp_string, sortp_string_index, sortp_dp
   use mod_random, only: r8_uniform_01, i4_uniform, perm_uniform
   use mod_integrate, only: integrator, simp38
   use mod_root, only: do_safe_root, do_safe_root_with_guess
   use mod_solout_root, only: do_solout_root, do_solout_brackets
   use mod_dopri5, only: cdopri, contd5, do_dopri5, dopcor, hinit5 => hinit
   use mod_dop853, only: contd8, do_dop853, dp86co, hinit8 => hinit
   use mod_rosenbrock, only: calculate_work_sizes, contro3, contro4, do_rodas, &
      do_ros2, do_rose2, do_ros3p, do_ros3pl, do_rodas3, do_rodas4, do_rodasp, &
      ros2_coeffs, rose2_coeffs, ros3p_coeffs, ros3pl_coeffs, rodas3_coeffs, &
      rodas4_coeffs, rodasp_coeffs, roscor
   use mod_dc_decsol, only: decomc, decomr, decsol_done, decsolc_done, &
      estrad, slvrad, slvrod
   use mod_newton, only: do_newton, do_newton_wrapper, get_newton_work_sizes
   use mod_bobyqa, only: do_bobyqa, bobyqb, altmov, prelim, rescue, trsbox, &
      bobyqa_update => update
   use mod_newuoa, only: newuob, biglag, trsapp, newuoa_update => update
   use mod_simplex, only: do_simplex
   use num_r2_support
   use num_r2_callbacks
   implicit none
contains

   subroutine run_search_qsort(u, rc)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      real(sp) :: vec_inc(7), vec_dec(7), vals_sg(10), sg_nan, sg_ninf, sg_pinf
      real(dp) :: vals_dp(15)
      integer :: i, j, hint, loc, idx15(15), idx14(14), si(14), hints(5)
      character(len=6) :: strs(8)

      vec_inc = [-2.5_sp, -0.0_sp, 0.5_sp, 1.5_sp, 1.5_sp, 4.0_sp, 10.0_sp]
      vec_dec = [10.0_sp, 4.0_sp, 1.5_sp, 1.5_sp, 0.5_sp, -0.0_sp, -2.5_sp]
      sg_nan = ieee_value(0.0_sp, ieee_quiet_nan)
      sg_pinf = ieee_value(0.0_sp, ieee_positive_inf)
      sg_ninf = ieee_value(0.0_sp, ieee_negative_inf)
      vals_sg = [-3.0_sp, -2.5_sp, 0.0_sp, 1.0_sp, 1.5_sp, 3.0_sp, 10.0_sp, 20.0_sp, sg_nan, sg_pinf]
      hints = [0, 1, 3, 6, 8]
      do i = 1, 10
         do j = 1, 5
            hint = hints(j)
            loc = binary_search_sg(7, vec_inc, hint, vals_sg(i))
            call emit_row(u, rc, 'BS_SG', 'inc_'//trim(pack_i32([i, j], 2)), &
               hex32(vals_sg(i))//' '//trim(pack_i32([hint, loc], 2)))
            loc = binary_search_sg(7, vec_dec, hint, vals_sg(i))
            call emit_row(u, rc, 'BS_SG', 'dec_'//trim(pack_i32([i, j], 2)), &
               hex32(vals_sg(i))//' '//trim(pack_i32([hint, loc], 2)))
         end do
      end do
      call emit_row(u, rc, 'BS_SG', 'n1', hex32(1.0_sp)//' '//trim(pack_i32([binary_search_sg(1, vec_inc(1:1), 1, 1.0_sp)], 1)))
      call emit_row(u, rc, 'BS_SG', 'n0', hex32(1.0_sp)//' '//trim(pack_i32([binary_search_sg(0, vec_inc(1:1), 0, 1.0_sp)], 1)))

      strs = ['zeta  ', 'alpha ', 'alpha ', 'Zeta  ', 'beta  ', 'b     ', '0     ', 'gamma ']
      idx14(1:8) = 0
      call sortp_string(8, idx14(1:8), strs)
      call emit_row(u, rc, 'QSORT', 'sortp_string_8', trim(pack_i32(idx14(1:8), 8)))

      si = [8, 1, 5, 2, 3, 7, 4, 6, 1, 2, 5, 8, 6, 3]
      idx14 = 0
      call sortp_string_index(14, idx14, si, strs)
      call emit_row(u, rc, 'QSORT', 'sortp_string_index_14', trim(pack_i32(idx14, 14)))
      idx14 = 0
      call qsort_string_index(idx14, 14, si, strs)
      call emit_row(u, rc, 'QSORT', 'qsort_string_index_14', trim(pack_i32(idx14, 14)))

      do i = 1, 15
         vals_dp(i) = g_det(i*7 + 3)
      end do
      vals_dp(4) = vals_dp(1)
      idx15 = 0
      call sortp_dp(15, idx15, vals_dp)
      call emit_row(u, rc, 'QSORT', 'sortp_dp_15', trim(pack_hex64(vals_dp, 15))//' '//trim(pack_i32(idx15, 15)))
      idx15 = 0
      call qsort(idx15, 15, vals_dp)
      call emit_row(u, rc, 'QSORT', 'qsort_15', trim(pack_i32(idx15, 15)))
   end subroutine run_search_qsort

   subroutine run_random_utils(u, rc)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      integer :: s1, s2, i4v, perm(7), i
      real(dp) :: r8v, a0, a1, a2, yv, x0, x1, x2, x
      real(dp) :: xs(6), ys(6), pinf, ninf, nanv
      integer :: ierr

      pinf = ieee_value(0.0_dp, ieee_positive_inf)
      ninf = ieee_value(0.0_dp, ieee_negative_inf)
      nanv = ieee_value(0.0_dp, ieee_quiet_nan)

      do i = 1, 3
         s1 = merge(1, merge(123456789, 2147483646, i == 2), i == 1)
         s2 = s1
         r8v = r8_uniform_01(s1)
         call emit_row(u, rc, 'RAND', 'r8_'//char(48 + i), &
            trim(pack_i32([s2, s1], 2))//' '//hex64(r8v))
         s1 = s2
         i4v = i4_uniform(-5, 17, s1)
         call emit_row(u, rc, 'RAND', 'i4_'//char(48 + i), &
            trim(pack_i32([s2, i4v, s1], 3)))
         s1 = s2
         perm = 0
         call perm_uniform(7, 1, s1, perm)
         call emit_row(u, rc, 'RAND', 'perm_'//char(48 + i), &
            trim(pack_i32([s2, s1], 2))//' '//trim(pack_i32(perm, 7)))
      end do

      xs = [-2.0_dp, 0.0_dp, -0.0_dp, 1.5_dp, pinf, nanv]
      ys = [3.5_dp, -1.25_dp, -0.0_dp, 1.0e100_dp, ninf, nanv]
      do i = 1, 6
         x0 = xs(i); x1 = xs(mod(i, 6) + 1); x2 = xs(mod(i + 2, 6) + 1)
         yv = linear_interp(x0, ys(i), x1, ys(mod(i, 6) + 1), x2)
         call emit_row(u, rc, 'LINTERP', 'grid_'//char(48 + i), &
            trim(pack_hex64([x0, ys(i), x1, ys(mod(i, 6) + 1), x2, yv], 6)))
      end do
      yv = linear_interp(1.5_dp, 2.0_dp, 1.5_dp, 4.0_dp, 0.5_dp)
      call emit_row(u, rc, 'LINTERP', 'equal_x', &
         trim(pack_hex64([1.5_dp, 2.0_dp, 1.5_dp, 4.0_dp, 0.5_dp, yv], 6)))

      do i = 1, 10
         if (i <= 5) then
            x0 = 1.0_dp; x1 = 2.0_dp; x2 = 5.0_dp
            x = merge(-0.5_dp, merge(1.0_dp, merge(1.4_dp, merge(3.5_dp, 6.0_dp, i == 4), i == 3), i == 2), i == 1)
         else if (i <= 8) then
            x0 = 5.0_dp; x1 = 2.0_dp; x2 = 1.0_dp
            x = merge(6.0_dp, merge(3.5_dp, 1.4_dp, i == 7), i == 6)
         else if (i == 9) then
            x0 = 1.0_dp; x1 = 3.0_dp; x2 = 2.0_dp; x = 1.5_dp
         else
            x0 = -0.0_dp; x1 = 1.0_dp; x2 = 2.0_dp; x = nanv
         end if
         a0 = -99.0_dp; a1 = -99.0_dp; a2 = -99.0_dp
         call two_piece_linear_coeffs(x, x0, x1, x2, a0, a1, a2, ierr)
         call emit_row(u, rc, 'TWOPC', 'c_'//trim(pack_i32([i], 1)), &
            trim(pack_hex64([x, x0, x1, x2, a0, a1, a2], 7))//' '//trim(pack_i32([ierr], 1)))
      end do
   end subroutine run_random_utils

   subroutine run_quadrature_rk(u, rc)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      real(dp) :: args(4), res, v, rwork(128), nanv
      integer :: ierr, iwork(16), i

      nanv = ieee_value(0.0_dp, ieee_quiet_nan)

      do i = 1, 6
         ierr = 0
         if (i == 1) then
            args = [1.0_dp, 2.0_dp, -3.0_dp, 1.5_dp]
            res = simp38(int_poly, 0.0_dp, 2.0_dp, args, ierr)
            call emit_row(u, rc, 'INTG', 'simp38_poly', hex64(res)//' '//trim(pack_i32([ierr], 1)))
         else if (i == 2) then
            args = [2.0_dp, 3.0_dp, 0.0_dp, 0.0_dp]
            res = integrator(int_poly, 0.0_dp, 3.141592653589793_dp, args, 1.0e-10_dp, 1.0e-10_dp, 12, ierr)
            call emit_row(u, rc, 'INTG', 'integrator_sin', hex64(res)//' '//trim(pack_i32([ierr], 1)))
         else if (i == 3) then
            args = [2.0_dp, 3.0_dp, 0.0_dp, 0.0_dp]
            res = integrate(int_poly, 0.0_dp, 3.141592653589793_dp, args, 1.0e-10_dp, 1.0e-10_dp, 12, ierr)
            call emit_row(u, rc, 'INTG', 'integrate_sin', hex64(res)//' '//trim(pack_i32([ierr], 1)))
         else if (i == 4) then
            args = [3.0_dp, 0.0_dp, 0.0_dp, 0.0_dp]
            res = integrator(int_poly, -1.0_dp, 1.0_dp, args, 1.0e-8_dp, 1.0e-8_dp, 8, ierr)
            call emit_row(u, rc, 'INTG', 'integrator_zero_val1', hex64(res)//' '//trim(pack_i32([ierr], 1)))
         else if (i == 5) then
            args = [4.0_dp, nanv, 0.0_dp, 0.0_dp]
            res = simp38(int_poly, 0.0_dp, 1.0_dp, args, ierr)
            call emit_row(u, rc, 'INTG', 'simp38_nan', hex64(res)//' '//trim(pack_i32([ierr], 1)))
         else
            args = [1.0_dp, 1.0_dp, 0.0_dp, 0.0_dp]
            res = integrator(int_poly, 2.0_dp, 1.0_dp, args, 1.0e-8_dp, 1.0e-8_dp, 4, ierr)
            call emit_row(u, rc, 'INTG', 'integrator_bad_bounds', trim(pack_i32([ierr], 1)))
         end if
      end do

      block
         real(dp) :: c2,c3,c4,c5, e1,e3,e4,e5,e6,e7, a21,a31,a32,a41,a42,a43
         real(dp) :: a51,a52,a53,a54,a61,a62,a63,a64,a65, a71,a73,a74,a75,a76
         real(dp) :: d1,d3,d4,d5,d6,d7
         call cdopri(c2,c3,c4,c5, e1,e3,e4,e5,e6,e7, a21,a31,a32,a41,a42,a43, &
            a51,a52,a53,a54,a61,a62,a63,a64,a65, a71,a73,a74,a75,a76, d1,d3,d4,d5,d6,d7)
         call emit_row(u, rc, 'DENSE', 'cdopri', trim(pack_hex64([ &
            c2,c3,c4,c5, e1,e3,e4,e5,e6,e7, a21,a31,a32,a41,a42,a43, &
            a51,a52,a53,a54,a61,a62,a63,a64,a65, a71,a73,a74,a75,a76, d1,d3,d4,d5,d6,d7], 36)))
      end block

      do i = 1, 12
         rwork(i) = g_det(i + 10)
      end do
      rwork(11) = 1.5_dp; rwork(12) = 0.25_dp
      iwork(1) = 2; iwork(2) = 3; iwork(3) = 3
      v = contd5(3, 1.35_dp, rwork(1:12), iwork(1:3), ierr)
      call emit_row(u, rc, 'DENSE', 'contd5_dup', hex64(v)//' '//trim(pack_i32([ierr], 1)))
      iwork(1) = 2; iwork(2) = 2; iwork(3) = 5
      v = contd5(5, 1.35_dp, rwork(1:12), iwork(1:3), ierr)
      call emit_row(u, rc, 'DENSE', 'contd5_5', hex64(v)//' '//trim(pack_i32([ierr], 1)))
      v = contd5(99, 1.35_dp, rwork(1:12), iwork(1:3), ierr)
      call emit_row(u, rc, 'DENSE', 'contd5_miss', hex64(v)//' '//trim(pack_i32([ierr], 1)))

      do i = 1, 20
         rwork(i) = g_det(i + 50)
      end do
      rwork(17) = 1.5_dp; rwork(18) = 0.25_dp
      iwork(1) = 2; iwork(2) = 2; iwork(3) = 2
      v = contd8(2, 1.35_dp, rwork(1:20), iwork(1:3), ierr)
      call emit_row(u, rc, 'DENSE', 'contd8_dup', hex64(v)//' '//trim(pack_i32([ierr], 1)))
      v = contd8(99, 1.35_dp, rwork(1:20), iwork(1:3), ierr)
      call emit_row(u, rc, 'DENSE', 'contd8_miss', hex64(v)//' '//trim(pack_i32([ierr], 1)))

      do i = 1, 15
         rwork(i) = g_det(i + 90)
      end do
      rwork(1) = 2.0_dp; rwork(2) = 0.4_dp
      iwork(1) = 2
      ierr = 99
      v = contro3(2, 1.75_dp, rwork, iwork, ierr)
      call emit_row(u, rc, 'DENSE', 'contro3_ok', hex64(v)//' '//trim(pack_i32([ierr], 1)))
      v = contro3(5, 1.75_dp, rwork, iwork, ierr)
      call emit_row(u, rc, 'DENSE', 'contro3_oob', hex64(v)//' '//trim(pack_i32([ierr], 1)))
      v = contro4(2, 1.75_dp, rwork, iwork, ierr)
      call emit_row(u, rc, 'DENSE', 'contro4_ok', hex64(v)//' '//trim(pack_i32([ierr], 1)))
      v = contro4(5, 1.75_dp, rwork, iwork, ierr)
      call emit_row(u, rc, 'DENSE', 'contro4_oob', hex64(v)//' '//trim(pack_i32([ierr], 1)))
   end subroutine run_quadrature_rk

   subroutine run_root_solout(u, rc)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      real(dp) :: xr, x1, x3, y1, y3, epsx, epsy
      real(dp) :: rwork_y(8)
      integer :: iwork_y(4), ierr, imax, newt_imax, lrpar, lipar
      integer, pointer :: ipar(:)
      real(dp), pointer :: rpar(:)

      lrpar = 4; lipar = 4
      allocate (rpar(lrpar), ipar(lipar))
      epsx = 1.0e-12_dp; epsy = 1.0e-12_dp; imax = 80; newt_imax = 10

      rpar = [2.0_dp, 1.5_dp, 0.0_dp, 0.0_dp]
      ipar = [1, 0, 0, 0]
      x1 = 0.0_dp; x3 = 3.0_dp; y1 = -2.0_dp; y3 = 7.0_dp
      xr = safe_root(root_fn, x1, x3, y1, y3, imax, epsx, epsy, lrpar, rpar, lipar, ipar, ierr)
      call emit_row(u, rc, 'ROOT', 'safe_root_sq2', hex64(xr)//' '//trim(pack_i32([ierr], 1)))

      xr = do_safe_root(root_fn, 1.4_dp, x1, x3, y1, y3, imax, epsx, epsy, lrpar, rpar, lipar, ipar, ierr)
      call emit_row(u, rc, 'ROOT', 'do_safe_root_sq2', hex64(xr)//' '//trim(pack_i32([ierr], 1)))

      ipar(1) = 2; rpar(1) = 5.0_dp
      xr = safe_root_with_guess(root_fn, 2.5_dp, 0.5_dp, arg_not_provided, arg_not_provided, &
         arg_not_provided, arg_not_provided, newt_imax, imax, epsx, epsy, lrpar, rpar, lipar, ipar, ierr)
      call emit_row(u, rc, 'ROOT', 'srwg_cubic_no_br', hex64(xr)//' '//trim(pack_i32([ierr], 1)))

      ipar(1) = 3; rpar(1) = 3.0_dp
      xr = do_safe_root_with_guess(root_fn, 0.5_dp, 0.3_dp, 0.0_dp, 2.0_dp, -2.0_dp, exp(2.0_dp) - 3.0_dp, &
         newt_imax, imax, epsx, epsy, lrpar, rpar, lipar, ipar, ierr)
      call emit_row(u, rc, 'ROOT', 'do_srwg_exp_br', hex64(xr)//' '//trim(pack_i32([ierr], 1)))

      rwork_y = [ -2.0_dp, 0.0_dp, 1.0_dp, 0.5_dp, 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp ]
      iwork_y = [ 1, 0, 0, 0 ]
      ipar = [ 1, 1, 0, 0 ]
      rpar = [ 1.0_dp, 0.0_dp, 1.0_dp, 0.0_dp ]
      x1 = 0.0_dp; x3 = 0.0_dp; y1 = 0.0_dp; y3 = 0.0_dp
      call do_solout_brackets(1.0_dp, 0.4_dp, x1, x3, solout_root_fn, y1, y3, 20, &
         rwork_y, iwork_y, fake_interp_y, lrpar, rpar, lipar, ipar, ierr)
      call emit_row(u, rc, 'SOLOUT_ROOT', 'do_br_pos', trim(pack_hex64([x1, x3, y1, y3], 4))//' '//trim(pack_i32([ierr], 1)))

      call do_solout_brackets(1.0_dp, -0.4_dp, x1, x3, solout_root_fn, y1, y3, 20, &
         rwork_y, iwork_y, fake_interp_y, lrpar, rpar, lipar, ipar, ierr)
      call emit_row(u, rc, 'SOLOUT_ROOT', 'do_br_neg', trim(pack_hex64([x1, x3, y1, y3], 4))//' '//trim(pack_i32([ierr], 1)))

      x1 = 0.5_dp; x3 = 3.0_dp; y1 = -2.75_dp; y3 = 6.0_dp
      xr = do_solout_root(solout_root_fn, arg_not_provided, x1, x3, y1, y3, imax, epsx, epsy, &
         rwork_y, iwork_y, fake_interp_y, lrpar, rpar, lipar, ipar, ierr)
      call emit_row(u, rc, 'SOLOUT_ROOT', 'do_solout_root_sq3', hex64(xr)//' '//trim(pack_i32([ierr], 1)))

      ipar(1) = 0
      xr = do_solout_root(solout_root_fn, 1.7_dp, x1, x3, y1, y3, imax, epsx, epsy, &
         rwork_y, iwork_y, fake_interp_y, lrpar, rpar, lipar, ipar, ierr)
      call emit_row(u, rc, 'SOLOUT_ROOT', 'do_solout_root_ig_noderiv', hex64(xr)//' '//trim(pack_i32([ierr], 1)))

      iwork_y(1) = 2; rwork_y(1:3) = [1.0_dp, 0.5_dp, 0.0_dp]; rpar(1) = 2.0_dp
      xr = do_solout_root(solout_root_fn, arg_not_provided, 0.0_dp, 3.0_dp, -1.0_dp, exp(1.5_dp) - 2.0_dp, &
         imax, epsx, epsy, rwork_y, iwork_y, fake_interp_y, lrpar, rpar, lipar, ipar, ierr)
      call emit_row(u, rc, 'SOLOUT_ROOT', 'do_solout_root_exp', hex64(xr)//' '//trim(pack_i32([ierr], 1)))

      iwork_y(1) = 9
      call do_solout_brackets(1.0_dp, 0.2_dp, x1, x3, solout_root_fn, y1, y3, 10, &
         rwork_y, iwork_y, fake_interp_y, lrpar, rpar, lipar, ipar, ierr)
      call emit_row(u, rc, 'SOLOUT_ROOT', 'do_br_ierr', trim(pack_i32([ierr], 1)))
      deallocate (rpar, ipar)
   end subroutine run_root_solout

   subroutine run_ode_explicit(u, rc)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      real(dp) :: x, x0_v, xend, h, hmax, rtol(3), atol(3), y(3), f0(3), f1(3), y1(3)
      real(dp), target :: y_buf(3)
      real(dp), pointer :: y_ptr(:)
      real(dp), target :: work(160), k1(3), k2(3), k3(3), k4(3), k5(3), k6(3), k7(3), k8(3), k9(3), k10(3), ysti(3)
      real(dp), pointer :: work_ptr(:)
      real(dp) :: rwork(40), hret, xend_c, hmax_c, uround_c, safe_c, beta_c, fac1_c, fac2_c
      integer, target :: iwork(160)
      integer, pointer :: iwork_ptr(:)
      integer :: icomp(3), idid, ierr, itol, iout, nmax, lwork, liwork
      integer :: nfcn, nstep, naccpt, nrejct, lrpar, lipar, c, meth_c, nstiff_c, nrd_c, n_c, itol_c, iout_c, lout_c, nmax_c
      integer, pointer :: ipar(:)
      real(dp), pointer :: rpar(:)

      lrpar = 4; lipar = 4
      allocate (rpar(lrpar), ipar(lipar))

      rpar = [1.0_dp, 0.25_dp, 0.0_dp, 0.0_dp]; ipar = [3, 0, 0, 0]
      y_buf = [1.0_dp, -0.5_dp, 0.25_dp]
      rtol = [1.0e-6_dp, 1.0e-7_dp, 1.0e-8_dp]
      atol = [1.0e-8_dp, 1.0e-9_dp, 1.0e-10_dp]
      call ode_fcn(3, 0.0_dp, 0.0_dp, y_buf, f0, lrpar, rpar, lipar, ipar, ierr)
      x0_v = 0.0_dp
      hret = hinit5(3, ode_fcn, x0_v, y_buf, 1.0_dp, 1.0_dp, f0, f1, y1, 5, 0.5_dp, atol, rtol, 1, lrpar, rpar, lipar, ipar, ierr)
      call emit_row(u, rc, 'ODE_HINIT', 'hinit5_vec', hex64(hret)//' '//trim(pack_i32([ierr], 1)))
      x0_v = 0.0_dp
      hret = hinit8(3, ode_fcn, x0_v, y_buf, 1.0_dp, -1.0_dp, f0, f1, y1, 8, 1.0_dp, atol(1:1), rtol(1:1), 0, lrpar, rpar, lipar, ipar, ierr)
      call emit_row(u, rc, 'ODE_HINIT', 'hinit8_neg', hex64(hret)//' '//trim(pack_i32([ierr], 1)))
      y_buf = 0.0_dp; f0 = 0.0_dp; x0_v = 0.0_dp
      hret = hinit5(3, ode_fcn, x0_v, y_buf, 1.0_dp, 1.0_dp, f0, f1, y1, 5, 1.0_dp, atol(1:1), rtol(1:1), 0, lrpar, rpar, lipar, ipar, ierr)
      call emit_row(u, rc, 'ODE_HINIT', 'hinit5_zero', hex64(hret)//' '//trim(pack_i32([ierr], 1)))

      do c = 1, 6
         work = 0.0_dp; iwork = 0
         g_solout_count = 0; g_solout_interp = 0.0_dp; g_solout_last_y = 0.0_dp
         x = 0.0_dp; h = 0.0_dp; hmax = 0.0_dp; nmax = 0
         rpar = [1.0_dp, 0.25_dp, 0.0_dp, 0.0_dp]; ipar = [3, 0, 0, 0]
         if (c == 1) then
            xend = 1.5_dp; itol = 0; iout = 1
            iwork(5) = 2; iwork(21) = 1; iwork(22) = 3
         else if (c == 2) then
            xend = 1.0_dp; itol = 1; iout = 2
            work(1) = 1.0e-15_dp; work(2) = 0.85_dp; work(3) = 0.3_dp
            work(4) = 8.0_dp; work(5) = 0.04_dp; hmax = 0.2_dp; h = 0.05_dp; nmax = 500
            iwork(4) = 200; iwork(5) = 3; iwork(21:23) = [1, 2, 3]
         else if (c == 3) then
            x = 1.0_dp; xend = 0.0_dp; itol = 0; iout = 2
            iwork(5) = 1; iwork(21) = 2; ipar(4) = 3
         else if (c == 4) then
            x = 0.0_dp; xend = 2.0_dp
            rpar(1) = 1.0e-4_dp; ipar(1) = 2; itol = 0; iout = 0; iwork(4) = 1
         else if (c == 5) then
            xend = 10.0_dp; itol = 0; iout = 0; nmax = 2
         else
            xend = 0.5_dp; itol = 0; iout = 2; ipar(4) = -2
            iwork(5) = 1; iwork(21) = 1
         end if

         if (c == 4) then
            lwork = 8*2 + 5*2 + 21; liwork = 2 + 21
            y_buf(1:2) = [2.0_dp, 0.0_dp]; y_ptr => y_buf(1:2)
            work_ptr => work; iwork_ptr => iwork
            call dopri5(2, ode_fcn, x, y_ptr, xend, h, hmax, nmax, rtol(1:1), atol(1:1), itol, solout_dopri5, iout, &
               work_ptr, lwork, iwork_ptr, liwork, lrpar, rpar, lipar, ipar, 0, idid)
            call emit_row(u, rc, 'DOPRI5', 'case_'//char(48 + c), &
               trim(pack_i32([idid, iwork(17:20)], 5))//' '//trim(pack_hex64([x, y_buf(1), y_buf(2), work(7)], 4)))
         else
            lwork = 8*3 + 5*3 + 23; liwork = 3 + 21
            y_buf = [1.0_dp, -0.5_dp, 0.25_dp]; y_ptr => y_buf(1:3)
            call do_dopri5(3, ode_fcn, x, y_ptr, xend, h, hmax, nmax, rtol, atol, itol, solout_dopri5, iout, &
               work, lwork, iwork, liwork, lrpar, rpar, lipar, ipar, 0, idid)
            call emit_row(u, rc, 'DOPRI5', 'case_'//char(48 + c), &
               trim(pack_i32([idid, g_solout_count, iwork(17:20)], 6))//' '// &
               trim(pack_hex64([x, y_buf(1), y_buf(2), y_buf(3), work(7), g_solout_interp], 6)))
         end if

         work = 0.0_dp; iwork = 0; x = merge(1.0_dp, 0.0_dp, c == 3); h = merge(0.05_dp, 0.0_dp, c == 2)
         g_solout_count = 0; g_solout_interp = 0.0_dp
         if (c == 1) then
            iwork(5) = 2; iwork(21) = 1; iwork(22) = 3
         else if (c == 2) then
            work(1) = 1.0e-15_dp; work(2) = 0.85_dp; work(3) = 0.3_dp
            work(4) = 8.0_dp; work(5) = 0.04_dp; iwork(4) = 200; iwork(5) = 3; iwork(21:23) = [1, 2, 3]
         else if (c == 3) then
            iwork(5) = 1; iwork(21) = 2; ipar(4) = 3
         else if (c == 4) then
            iwork(4) = 1
         else if (c == 5) then
            nmax = 2
         else
            iwork(5) = 1; iwork(21) = 1
         end if
         if (c == 4) then
            lwork = 11*2 + 8*2 + 21; liwork = 2 + 21
            y_buf(1:2) = [2.0_dp, 0.0_dp]; y_ptr => y_buf(1:2)
            work_ptr => work; iwork_ptr => iwork
            call dop853(2, ode_fcn, x, y_ptr, xend, h, hmax, nmax, rtol(1:1), atol(1:1), itol, solout_dopri5, iout, &
               work_ptr, lwork, iwork_ptr, liwork, lrpar, rpar, lipar, ipar, 0, idid)
            call emit_row(u, rc, 'DOP853', 'case_'//char(48 + c), &
               trim(pack_i32([idid, iwork(17:20)], 5))//' '//trim(pack_hex64([x, y_buf(1), y_buf(2), work(7)], 4)))
         else
            lwork = 11*3 + 8*3 + 21; liwork = 3 + 21
            y_buf = [1.0_dp, -0.5_dp, 0.25_dp]; y_ptr => y_buf(1:3)
            call do_dop853(3, ode_fcn, x, y_ptr, xend, h, hmax, nmax, rtol, atol, itol, solout_dopri5, iout, &
               work, lwork, iwork, liwork, lrpar, rpar, lipar, ipar, 0, idid)
            call emit_row(u, rc, 'DOP853', 'case_'//char(48 + c), &
               trim(pack_i32([idid, g_solout_count, iwork(17:20)], 6))//' '// &
               trim(pack_hex64([x, y_buf(1), y_buf(2), y_buf(3), work(7), g_solout_interp], 6)))
         end if
      end do

      x = 0.0_dp; y = [1.0_dp, -0.5_dp, 0.25_dp]; h = 0.05_dp
      rpar = [1.0_dp, 0.25_dp, 0.0_dp, 0.0_dp]; ipar = [3, 0, 0, 0]
      icomp = [1, 2, 3]; nfcn = 0; nstep = 0; naccpt = 0; nrejct = 0
      rwork = 0.0_dp; y1 = 0.0_dp; k1 = 0.0_dp; k2 = 0.0_dp; k3 = 0.0_dp
      k4 = 0.0_dp; k5 = 0.0_dp; k6 = 0.0_dp; ysti = 0.0_dp; g_solout_count = 0
      n_c = 3; xend_c = 0.4_dp; hmax_c = 0.2_dp; itol_c = 1; lout_c = 0; iout_c = 1; nmax_c = 1000
      uround_c = 2.3e-16_dp; meth_c = 1; nstiff_c = 100; safe_c = 0.9_dp
      beta_c = 0.04_dp; fac1_c = 0.2_dp; fac2_c = 10.0_dp; nrd_c = 3
      call dopcor(n_c, ode_fcn, x, y, xend_c, hmax_c, h, rtol, atol, itol_c, lout_c, &
         solout_dopri5, iout_c, idid, nmax_c, uround_c, meth_c, nstiff_c, safe_c, beta_c, fac1_c, fac2_c, &
         y1, k1, k2, k3, k4, k5, k6, ysti, rwork(1:3+5*3), icomp, nrd_c, lrpar, rpar, lipar, ipar, &
         nfcn, nstep, naccpt, nrejct)
      call emit_row(u, rc, 'DOPCOR', 'direct_3d', &
         trim(pack_i32([idid, nfcn, nstep, naccpt, nrejct], 5))//' '//trim(pack_hex64([x, h, y(1), y(2), y(3)], 5)))

      x = 0.0_dp; y = [1.0_dp, -0.5_dp, 0.25_dp]; h = 0.05_dp
      nfcn = 0; nstep = 0; naccpt = 0; nrejct = 0; rwork = 0.0_dp
      k7 = 0.0_dp; k8 = 0.0_dp; k9 = 0.0_dp; k10 = 0.0_dp
      xend_c = 0.4_dp; hmax_c = 0.2_dp; beta_c = 0.0_dp; fac1_c = 0.333_dp; fac2_c = 6.0_dp
      call dp86co(n_c, ode_fcn, x, y, xend_c, hmax_c, h, rtol, atol, itol_c, lout_c, &
         solout_dopri5, iout_c, idid, nmax_c, uround_c, meth_c, nstiff_c, safe_c, beta_c, fac1_c, fac2_c, &
         k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, y1, rwork(1:3+8*3), icomp, nrd_c, &
         lrpar, rpar, lipar, ipar, nfcn, nstep, naccpt, nrejct)
      call emit_row(u, rc, 'DP86CO', 'direct_3d', &
         trim(pack_i32([idid, nfcn, nstep, naccpt, nrejct], 5))//' '//trim(pack_hex64([x, h, y(1), y(2), y(3)], 5)))
      deallocate (rpar, ipar)
   end subroutine run_ode_explicit

   subroutine run_ros_implicit(u, rc)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      real(dp) :: ros_m(6), ros_e(6), ros_d(6, 6), ra(6, 6), rc_m(6, 6), rd(6, 6)
      real(dp) :: ros_alpha(6), ros_gamma(6)
      integer :: ros_elo, s, ns, lwork, liwork, idid, max_steps
      logical :: no_aux, ros_newf(6)
      character(len=12) :: ros_name
      real(dp) :: x, xend, h, max_step_size, rtol(4), atol(4)
      real(dp), target :: y_buf(4)
      real(dp), pointer :: y_ptr(:), work(:), rpar(:), rpar_decsol(:), lblk(:), dblk(:), ublk(:), &
         uf_lblk(:), uf_dblk(:), uf_ublk(:)
      integer, pointer :: iwork(:), ipar(:), ipar_decsol(:)
      integer :: lrpar, lipar, lrd, lid, lr, li, ieynew, iedy1, iedy, ieak, iefx, iecon, &
         iejac, iemas, iee, iesj, iesa, ieip, ieia, ieja

      do s = 1, 7
         ns = merge(2, merge(3, merge(4, 6, s == 4 .or. s == 5), s == 2 .or. s == 3), s == 1)
         ros_m = 0.0_dp; ros_e = 0.0_dp; ros_d = 0.0_dp; ra = 0.0_dp; rc_m = 0.0_dp
         rd = 0.0_dp; ros_alpha = 0.0_dp; ros_gamma = 0.0_dp; ros_newf = .false.
         if (s == 1) call ros2_coeffs(ns, ra(1:ns,1:ns), rc_m(1:ns,1:ns), rd(1:ns,1:ns), ros_d(1:ns,1:ns), ros_m(1:ns), ros_e(1:ns), ros_alpha(1:ns), ros_gamma(1:ns), ros_newf(1:ns), ros_elo, no_aux, ros_name)
         if (s == 2) call rose2_coeffs(ns, ra(1:ns,1:ns), rc_m(1:ns,1:ns), rd(1:ns,1:ns), ros_d(1:ns,1:ns), ros_m(1:ns), ros_e(1:ns), ros_alpha(1:ns), ros_gamma(1:ns), ros_newf(1:ns), ros_elo, no_aux, ros_name)
         if (s == 3) call ros3p_coeffs(ns, ra(1:ns,1:ns), rc_m(1:ns,1:ns), rd(1:ns,1:ns), ros_d(1:ns,1:ns), ros_m(1:ns), ros_e(1:ns), ros_alpha(1:ns), ros_gamma(1:ns), ros_newf(1:ns), ros_elo, no_aux, ros_name)
         if (s == 4) call ros3pl_coeffs(ns, ra(1:ns,1:ns), rc_m(1:ns,1:ns), rd(1:ns,1:ns), ros_d(1:ns,1:ns), ros_m(1:ns), ros_e(1:ns), ros_alpha(1:ns), ros_gamma(1:ns), ros_newf(1:ns), ros_elo, no_aux, ros_name)
         if (s == 5) call rodas3_coeffs(ns, ra(1:ns,1:ns), rc_m(1:ns,1:ns), rd(1:ns,1:ns), ros_d(1:ns,1:ns), ros_m(1:ns), ros_e(1:ns), ros_alpha(1:ns), ros_gamma(1:ns), ros_newf(1:ns), ros_elo, no_aux, ros_name)
         if (s == 6) call rodas4_coeffs(ns, ra(1:ns,1:ns), rc_m(1:ns,1:ns), rd(1:ns,1:ns), ros_d(1:ns,1:ns), ros_m(1:ns), ros_e(1:ns), ros_alpha(1:ns), ros_gamma(1:ns), ros_newf(1:ns), ros_elo, no_aux, ros_name)
         if (s == 7) call rodasp_coeffs(ns, ra(1:ns,1:ns), rc_m(1:ns,1:ns), rd(1:ns,1:ns), ros_d(1:ns,1:ns), ros_m(1:ns), ros_e(1:ns), ros_alpha(1:ns), ros_gamma(1:ns), ros_newf(1:ns), ros_elo, no_aux, ros_name)
         call emit_row(u, rc, 'ROS_COEFFS', 's_'//char(48 + s), &
            trim(pack_i32([ns, ros_elo, merge(1, 0, no_aux)], 3))//' '//trim(ros_name)//' '// &
            trim(pack_hex64(ros_m(1:ns), ns))//' '//trim(pack_hex64(ros_e(1:ns), ns))//' '// &
            trim(pack_hex64(ros_alpha(1:ns), ns))//' '//trim(pack_hex64(ros_gamma(1:ns), ns))//' '// &
            trim(pack_hex64(reshape(ra(1:ns,1:ns), [ns*ns]), ns*ns))//' '// &
            trim(pack_hex64(reshape(rc_m(1:ns,1:ns), [ns*ns]), ns*ns))//' '// &
            trim(pack_hex64(reshape(rd(1:ns,1:ns), [ns*ns]), ns*ns))//' '// &
            trim(pack_hex64(reshape(ros_d(1:ns,1:ns), [ns*ns]), ns*ns)))
      end do

      call calculate_work_sizes(4, 8, 4, 4, 4, 4, 0, lr, li, ieynew, iedy1, iedy, &
         ieak, iefx, iecon, iejac, iemas, iee, iesj, iesa, ieip, ieia, ieja)
      call emit_row(u, rc, 'ROS_WS', 'dense_4', trim(pack_i32([lr, li, ieynew, iedy1, iedy, &
         ieak, iefx, iecon, iejac, iemas, iee, iesj, iesa, ieip, ieia, ieja], 16)))

      lrpar = 4; lipar = 4; lrd = 64; lid = 8
      allocate (work(256), iwork(64), rpar(lrpar), ipar(lipar), rpar_decsol(lrd), ipar_decsol(lid))
      allocate (lblk(8), dblk(8), ublk(8), uf_lblk(8), uf_dblk(8), uf_ublk(8))

      do s = 1, 8
         work = 0.0_dp; iwork = 0; g_solout_count = 0; g_solout_interp = 0.0_dp
         x = 0.0_dp; xend = 0.5_dp; h = 1.0e-3_dp; max_step_size = 0.0_dp; max_steps = 5000
         y_buf(1:2) = [2.0_dp, 0.0_dp]; y_ptr => y_buf(1:2)
         rtol(1:2) = [1.0e-5_dp, 1.0e-5_dp]; atol(1:2) = [1.0e-6_dp, 1.0e-6_dp]
         rpar = [1.0e-2_dp, 0.0_dp, 0.0_dp, 0.0_dp]; ipar = [2, 0, 0, 0]
         lwork = size(work); liwork = size(iwork)
         call isolve(merge(-1, s, s == 8), 2, ode_fcn, x, y_ptr, xend, &
            h, max_step_size, max_steps, rtol(1:1), atol(1:1), 0, -1.0e99_dp, 1.0e99_dp, &
            ode_jac, 1, ode_sjac, 0, 0, 2, 2, null_mas, 0, 0, 0, &
            solout_dopri5, 1, mock_decsol, null_decsols, null_decsolblk, &
            lrd, rpar_decsol, lid, ipar_decsol, 0, 0, 0, &
            lblk, dblk, ublk, uf_lblk, uf_dblk, uf_ublk, null_fcn_blk_dble, null_jac_blk_dble, &
            work, lwork, iwork, liwork, lrpar, rpar, lipar, ipar, 0, idid)
         call emit_row(u, rc, 'ISOLVE', 's_'//char(48 + s), &
            trim(pack_i32([idid, g_solout_count, iwork(14:20)], 9))//' '// &
            trim(pack_hex64([x, h, y_buf(1), y_buf(2), g_solout_interp], 5)))
      end do

      do s = 1, 7
         work = 0.0_dp; iwork = 0; x = 0.0_dp; xend = 0.3_dp; h = 1.0e-3_dp
         y_buf = [1.0_dp, 0.5_dp, -0.25_dp, 0.1_dp]; y_ptr => y_buf(1:4)
         rtol = 1.0e-5_dp; atol = 1.0e-7_dp
         rpar = [1.0_dp, 0.25_dp, 0.0_dp, 0.0_dp]; ipar = [6, 1, 0, 0]
         lwork = size(work); liwork = size(iwork)
         if (s == 1) call do_ros2(4, ode_fcn, 0, x, y_ptr, xend, h, 0.0_dp, 5000, rtol(1:1), atol(1:1), 0, -1.0e99_dp, 1.0e99_dp, ode_jac, 1, ode_sjac, 0, 0, 1, 1, dummy_dfx, 0, null_mas, 0, 0, 0, dummy_solout, 0, mock_decsol, null_decsols, null_decsolblk, lrd, rpar_decsol, lid, ipar_decsol, 0, 0, 0, lblk, dblk, ublk, uf_lblk, uf_dblk, uf_ublk, null_fcn_blk_dble, null_jac_blk_dble, work, lwork, iwork, liwork, lrpar, rpar, lipar, ipar, 0, idid)
         if (s == 2) call do_rose2(4, ode_fcn, 0, x, y_ptr, xend, h, 0.0_dp, 5000, rtol(1:1), atol(1:1), 0, -1.0e99_dp, 1.0e99_dp, ode_jac, 1, ode_sjac, 0, 0, 1, 1, dummy_dfx, 0, null_mas, 0, 0, 0, dummy_solout, 0, mock_decsol, null_decsols, null_decsolblk, lrd, rpar_decsol, lid, ipar_decsol, 0, 0, 0, lblk, dblk, ublk, uf_lblk, uf_dblk, uf_ublk, null_fcn_blk_dble, null_jac_blk_dble, work, lwork, iwork, liwork, lrpar, rpar, lipar, ipar, 0, idid)
         if (s == 3) call do_ros3p(4, ode_fcn, 0, x, y_ptr, xend, h, 0.0_dp, 5000, rtol(1:1), atol(1:1), 0, -1.0e99_dp, 1.0e99_dp, ode_jac, 1, ode_sjac, 0, 0, 1, 1, dummy_dfx, 0, null_mas, 0, 0, 0, dummy_solout, 0, mock_decsol, null_decsols, null_decsolblk, lrd, rpar_decsol, lid, ipar_decsol, 0, 0, 0, lblk, dblk, ublk, uf_lblk, uf_dblk, uf_ublk, null_fcn_blk_dble, null_jac_blk_dble, work, lwork, iwork, liwork, lrpar, rpar, lipar, ipar, 0, idid)
         if (s == 4) call do_ros3pl(4, ode_fcn, 0, x, y_ptr, xend, h, 0.0_dp, 5000, rtol(1:1), atol(1:1), 0, -1.0e99_dp, 1.0e99_dp, ode_jac, 1, ode_sjac, 0, 0, 1, 1, dummy_dfx, 0, null_mas, 0, 0, 0, dummy_solout, 0, mock_decsol, null_decsols, null_decsolblk, lrd, rpar_decsol, lid, ipar_decsol, 0, 0, 0, lblk, dblk, ublk, uf_lblk, uf_dblk, uf_ublk, null_fcn_blk_dble, null_jac_blk_dble, work, lwork, iwork, liwork, lrpar, rpar, lipar, ipar, 0, idid)
         if (s == 5) call do_rodas3(4, ode_fcn, 0, x, y_ptr, xend, h, 0.0_dp, 5000, rtol(1:1), atol(1:1), 0, -1.0e99_dp, 1.0e99_dp, ode_jac, 1, ode_sjac, 0, 0, 1, 1, dummy_dfx, 0, null_mas, 0, 0, 0, dummy_solout, 0, mock_decsol, null_decsols, null_decsolblk, lrd, rpar_decsol, lid, ipar_decsol, 0, 0, 0, lblk, dblk, ublk, uf_lblk, uf_dblk, uf_ublk, null_fcn_blk_dble, null_jac_blk_dble, work, lwork, iwork, liwork, lrpar, rpar, lipar, ipar, 0, idid)
         if (s == 6) call do_rodas4(4, ode_fcn, 0, x, y_ptr, xend, h, 0.0_dp, 5000, rtol(1:1), atol(1:1), 0, -1.0e99_dp, 1.0e99_dp, ode_jac, 1, ode_sjac, 0, 0, 1, 1, dummy_dfx, 0, null_mas, 0, 0, 0, dummy_solout, 0, mock_decsol, null_decsols, null_decsolblk, lrd, rpar_decsol, lid, ipar_decsol, 0, 0, 0, lblk, dblk, ublk, uf_lblk, uf_dblk, uf_ublk, null_fcn_blk_dble, null_jac_blk_dble, work, lwork, iwork, liwork, lrpar, rpar, lipar, ipar, 0, idid)
         if (s == 7) call do_rodasp(4, ode_fcn, 0, x, y_ptr, xend, h, 0.0_dp, 5000, rtol(1:1), atol(1:1), 0, -1.0e99_dp, 1.0e99_dp, ode_jac, 1, ode_sjac, 0, 0, 1, 1, dummy_dfx, 0, null_mas, 0, 0, 0, dummy_solout, 0, mock_decsol, null_decsols, null_decsolblk, lrd, rpar_decsol, lid, ipar_decsol, 0, 0, 0, lblk, dblk, ublk, uf_lblk, uf_dblk, uf_ublk, null_fcn_blk_dble, null_jac_blk_dble, work, lwork, iwork, liwork, lrpar, rpar, lipar, ipar, 0, idid)
         call emit_row(u, rc, 'DO_ROS', 's_'//char(48 + s), &
            trim(pack_i32([idid, iwork(14:20)], 8))//' '//trim(pack_hex64([x, h, y_buf(1:4)], 6)))
      end do

      work = 0.0_dp; iwork = 0; x = 0.0_dp; xend = 0.25_dp; h = 1.0e-3_dp
      y_buf(1:2) = [2.0_dp, 0.0_dp]; y_ptr => y_buf(1:2); rpar = [1.0e-2_dp, 0.0_dp, 0.0_dp, 0.0_dp]
      ipar = [2, 0, compressed_row_sparse, 0]; ipar_decsol = [compressed_row_sparse, 0, 0, 0, 0, 0, 0, 0]
      call do_rodas(6, contro4, rodas4_coeffs, 2, ode_fcn, 0, x, y_ptr, xend, h, 0.0_dp, 2000, &
         rtol(1:1), atol(1:1), 0, -1.0e99_dp, 1.0e99_dp, null_jac, 1, ode_sjac, 4, compressed_row_sparse, 2, 2, &
         dummy_dfx, 0, null_mas, 0, 0, 0, dummy_solout, 0, null_decsol, mock_decsols, null_decsolblk, &
         lrd, rpar_decsol, lid, ipar_decsol, 0, 0, 0, lblk, dblk, ublk, uf_lblk, uf_dblk, uf_ublk, &
         null_fcn_blk_dble, null_jac_blk_dble, work, lwork, iwork, liwork, lrpar, rpar, lipar, ipar, 0, idid)
      call emit_row(u, rc, 'DO_RODAS', 'sparse_csr', &
         trim(pack_i32([idid, iwork(14:20)], 8))//' '//trim(pack_hex64([x, h, y_buf(1), y_buf(2)], 4)))

      work = 0.0_dp; iwork = 0; x = 0.0_dp; xend = 0.25_dp; h = 1.0e-3_dp
      y_buf = [1.0_dp, 0.5_dp, -0.25_dp, 0.1_dp]; y_ptr => y_buf(1:4)
      call do_rodas(6, contro4, rodas4_coeffs, 4, ode_fcn, 0, x, y_ptr, xend, h, 0.0_dp, 2000, &
         rtol(1:1), atol(1:1), 0, -1.0e99_dp, 1.0e99_dp, null_jac, 1, ode_sjac, 0, 0, 4, 4, &
         dummy_dfx, 0, null_mas, 0, 0, 0, dummy_solout, 0, null_decsol, null_decsols, mock_decsolblk, &
         lrd, rpar_decsol, lid, ipar_decsol, 1, 2, 2, lblk, dblk, ublk, &
         uf_lblk, uf_dblk, uf_ublk, blk_fcn, blk_jac, work, lwork, iwork, liwork, &
         lrpar, rpar, lipar, ipar, 0, idid)
      call emit_row(u, rc, 'DO_RODAS', 'blk_2x2', &
         trim(pack_i32([idid, iwork(14:20)], 8))//' '//trim(pack_hex64([x, h, y_buf(1:4)], 6)))

      ! Also exercise non-autonomous + analytic dfx + diag mass matrix through do_rodas
      work = 0.0_dp; iwork = 0; x = 0.0_dp; xend = 0.4_dp; h = 1.0e-3_dp
      y_buf(1:3) = [1.0_dp, -0.5_dp, 0.25_dp]; y_ptr => y_buf(1:3)
      rpar = [1.0_dp, 0.25_dp, 0.0_dp, 0.0_dp]; ipar = [3, 0, 0, 0]
      call do_rodas(6, contro4, rodas4_coeffs, 3, ode_fcn, 1, x, y_ptr, xend, h, 0.0_dp, 2000, &
         rtol(1:3), atol(1:3), 1, -1.0e99_dp, 1.0e99_dp, null_jac, 0, ode_sjac, 0, 0, 3, 3, &
         ode_dfx, 1, ode_mas, 1, 0, 0, solout_dopri5, 1, mock_decsol, null_decsols, null_decsolblk, &
         lrd, rpar_decsol, lid, ipar_decsol, 0, 0, 0, lblk, dblk, ublk, &
         uf_lblk, uf_dblk, uf_ublk, null_fcn_blk_dble, null_jac_blk_dble, work, lwork, iwork, liwork, &
         lrpar, rpar, lipar, ipar, 0, idid)
      call emit_row(u, rc, 'DO_RODAS', 'nonaut_mas', &
         trim(pack_i32([idid, iwork(14:20)], 8))//' '//trim(pack_hex64([x, h, y_buf(1:3)], 5)))

      block
         real(dp), target :: dy1_t(2), dy_t(2), ynew_t(2), ak1_t(12), e1_t(4), y2_t(2)
         real(dp), pointer :: dy1_p(:), dy_p(:), ynew_p(:), ak1_p(:), e1_p(:), y2_p(:)
         real(dp) :: fx(2), fjac(2, 2), fmas(2, 2), rwork_c(12), sj0(0), sa0(0)
         real(dp) :: rc_xend, rc_hmax, rc_ymin, rc_ymax, rc_uround, rc_fac1, rc_fac2, rc_safe
         logical :: rc_aut, rc_imp, rc_ban, rc_prd
         integer, target :: ip_t(2)
         integer, pointer :: ip_p(:)
         integer :: ia(3), ja0(0), nfcn, njac, nstep, naccpt, nrejct, ndec, nsol
         x = 0.0_dp; y2_t = [2.0_dp, 0.0_dp]; h = 1.0e-3_dp
         nfcn = 0; njac = 0; nstep = 0; naccpt = 0; nrejct = 0; ndec = 0; nsol = 0
         ynew_t = 0.0_dp; dy1_t = 0.0_dp; dy_t = 0.0_dp; ak1_t = 0.0_dp; fx = 0.0_dp
         fjac = 0.0_dp; e1_t = 0.0_dp; fmas = 0.0_dp
         rwork_c = 0.0_dp; ip_t = 0; ia = 0
         y2_p => y2_t; ynew_p => ynew_t; dy1_p => dy1_t; dy_p => dy_t
         ak1_p => ak1_t; e1_p => e1_t; ip_p => ip_t
         rpar = [1.0e-2_dp, 0.0_dp, 0.0_dp, 0.0_dp]; ipar = [2, 0, 0, 0]
         rc_xend = 0.2_dp; rc_hmax = 0.2_dp; rc_ymin = -1.0e99_dp; rc_ymax = 1.0e99_dp
         rc_uround = 2.3e-16_dp; rc_fac1 = 5.0_dp; rc_fac2 = 1.0_dp/3.0_dp; rc_safe = 0.9_dp
         rc_aut = .true.; rc_imp = .false.; rc_ban = .false.; rc_prd = .true.
         call roscor(6, contro4, rodas4_coeffs, 2, ode_fcn, x, y2_p, rc_xend, rc_hmax, h, &
            rtol(1:1), atol(1:1), 0, rc_ymin, rc_ymax, ode_jac, 1, ode_sjac, 0, 0, 2, 2, &
            dummy_dfx, 0, null_mas, 0, 0, solout_dopri5, 0, idid, 1000, rc_uround, 1, 1, &
            rc_fac1, rc_fac2, rc_safe, rc_aut, rc_imp, rc_ban, rc_prd, 2, 2, 2, &
            ynew_p, dy1_p, dy_p, ak1_p, fx, fjac, e1_p, fmas, ip_p, rwork_c, &
            mock_decsol, null_decsols, null_decsolblk, &
            0, 0, 0, lblk, dblk, ublk, uf_lblk, uf_dblk, uf_ublk, null_fcn_blk_dble, null_jac_blk_dble, &
            ia, ja0, sj0, sa0, lrd, rpar_decsol, lid, ipar_decsol, &
            0, 2, 2, 2, nfcn, njac, nstep, naccpt, nrejct, ndec, nsol, 0, lrpar, rpar, lipar, ipar)
         call emit_row(u, rc, 'ROSCOR', 'direct_vdpol', &
            trim(pack_i32([idid, nfcn, njac, nstep, naccpt, nrejct, ndec, nsol], 8))//' '// &
            trim(pack_hex64([x, h, y2_t(1), y2_t(2)], 4)))
      end block
      deallocate (work, iwork, rpar, ipar, rpar_decsol, ipar_decsol, lblk, dblk, ublk, uf_lblk, uf_dblk, uf_ublk)
   end subroutine run_ros_implicit

   subroutine run_decsol_glue(u, rc)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      integer :: ijob, ier, nfcn, i, j, k, n, nm1, m1, m2, lde1, ldjac, ldmas, mle, mue
      integer :: mbjac, mbb, mdiag, mdiff, mbdiag, nzmax, isparse, lrd, lid, lcd, lrpar, lipar
      integer :: jobs_all(12), jobs_rod(8)
      real(dp) :: fac1, alphn, betan, dd1, dd2, dd3, h, x, err_est, hd
      integer :: iphes(4), ia(5), ja(12)
      integer, target :: ip1_b(4), ip2_b(4)
      integer, pointer :: ip1(:), ip2(:), ipar(:), ipar_decsol(:)
      real(dp), target :: e1_b(32), lblk_b(8), dblk_b(8), ublk_b(8), uf_l_b(8), uf_d_b(8), uf_u_b(8)
      real(dp), pointer :: e1(:), ak(:), z1(:), z2(:), z3(:), cont(:), f1(:), f2(:), f3(:)
      real(dp), pointer :: rpar(:), rpar_decsol(:), lblk(:), dblk(:), ublk(:), uf_lblk(:), uf_dblk(:), uf_ublk(:)
      complex(dp), pointer :: cpar_decsol(:)
      real(dp) :: fjac(4, 4), fmas(4, 4), e2r(8, 4), e2i(8, 4), br(4), bi(4)
      real(dp) :: sparse_jac(12), sa(12), sar(12), sai(12), y0(4), y(4), scal(4), dy(4), fx(4), ynew(4)
      character(len=2) :: jstr

      lrd = 64; lid = 8; lcd = 4; lrpar = 4; lipar = 4
      allocate (ipar(lipar), ipar_decsol(lid))
      allocate (ak(4), z1(4), z2(4), z3(4), cont(4), f1(4), f2(4), f3(4))
      allocate (rpar(lrpar), rpar_decsol(lrd), cpar_decsol(lcd))

      jobs_all = [1, 2, 3, 4, 5, 8, 9, 11, 12, 13, 14, 15]
      jobs_rod = [1, 2, 3, 4, 5, 6, 8, 9]

      do j = 1, 4
         do i = 1, 4
            fjac(i, j) = 0.25_dp*g_det(i + 7*j)
            fmas(i, j) = merge(2.0_dp + 0.1_dp*dble(i), 0.15_dp*g_det(i*3 + j), i == j)
         end do
      end do
      do i = 1, 4
         y0(i) = 1.0_dp + 0.1_dp*dble(i)
         y(i) = y0(i) + 0.02_dp*dble(i)
         scal(i) = 1.0_dp + 0.25_dp*dble(i)
         z1(i) = 0.01_dp*dble(i); z2(i) = -0.02_dp*dble(i); z3(i) = 0.015_dp*dble(i)
         f1(i) = 0.3_dp*dble(i); f2(i) = -0.2_dp*dble(i); f3(i) = 0.1_dp*dble(i)
         dy(i) = 0.05_dp*dble(i); fx(i) = -0.04_dp*dble(i); ynew(i) = 0.12_dp*dble(i)
      end do
      isparse = compressed_row_sparse
      n = 4; nzmax = 4; ia(1:5) = [1, 2, 3, 4, 5]; ja(1:4) = [1, 2, 3, 4]
      do i = 1, 4
         sparse_jac(i) = fjac(i, i)
      end do
      rpar = [1.0_dp, 0.25_dp, 0.0_dp, 0.0_dp]
      ipar = [6, 0, compressed_row_sparse, 0]
      ipar_decsol = [compressed_row_sparse, 0, 0, 0, 0, 0, 0, 0]
      fac1 = 5.0_dp; alphn = 3.0_dp; betan = 4.0_dp; dd1 = 0.5_dp; dd2 = -0.3_dp; dd3 = 0.2_dp
      h = 0.05_dp; x = 0.2_dp; iphes = 0

      lblk => lblk_b; dblk => dblk_b; ublk => ublk_b
      uf_lblk => uf_l_b; uf_dblk => uf_d_b; uf_ublk => uf_u_b

      do k = 1, 12
         ijob = jobs_all(k)
         write (jstr, '(I2.2)') ijob
         if (ijob >= 11) then
            n = 4; m1 = 2; m2 = 1; nm1 = 2
         else
            n = 4; m1 = 0; m2 = 1; nm1 = 4
         end if
         mle = 1; mue = 1; mbjac = 3; mbb = 3; mdiag = 2; mdiff = 0; mbdiag = 2; ldjac = 4; ldmas = 4; lde1 = 4
         e1 => e1_b(1:lde1*nm1); ip1 => ip1_b(1:nm1); ip2 => ip2_b(1:nm1)
         e1 = 0.0_dp; ip1 = 0; ak = 0.0_dp; sa = 0.0_dp; rpar_decsol = 0.0_dp
         call decomr(n, fjac, ldjac, fmas, ldmas, 1, 1, m1, m2, nm1, fac1, e1, lde1, ip1, ak, ier, ijob, &
            .false., iphes, mle, mue, mbjac, mbb, mdiag, mdiff, mbdiag, &
            mock_decsol, mock_decsols, mock_decsolblk, 0, 0, 0, lblk, dblk, ublk, uf_lblk, uf_dblk, uf_ublk, &
            sparse_jac(1:nzmax), nzmax, isparse, ia(1:n+1), ja(1:nzmax), sa(1:nzmax), lrd, rpar_decsol, lid, ipar_decsol)
         call emit_row(u, rc, 'DECOMR', 'j_'//jstr, trim(pack_i32([ier], 1))//' '// &
            trim(pack_hex64(e1, lde1*nm1))//' '//trim(pack_hex64(sa(1:nzmax), nzmax)))

         nfcn = 0; err_est = 0.0_dp; cont = 0.0_dp; f1 = 0.3_dp; f2 = -0.2_dp
         call estrad(n, n, fjac, ldjac, 1, 1, fmas, ldmas, 1, 1, h, dd1, dd2, dd3, ode_fcn, nfcn, y0, y, ijob, x, &
            m1, m2, nm1, e1, lde1, z1, z2, z3, cont, f1, f2, ip1, iphes, scal, err_est, &
            .false., .false., fac1, lrpar, rpar, lipar, ipar, ier, &
            mle, mue, mbjac, mbb, mdiag, mdiff, mbdiag, &
            mock_decsol, mock_decsols, nzmax, isparse, ia(1:n+1), ja(1:nzmax), sa(1:nzmax), &
            lrd, rpar_decsol, lid, ipar_decsol)
         call emit_row(u, rc, 'ESTRAD', 'j_'//jstr, trim(pack_i32([ier, nfcn], 2))//' '// &
            hex64(err_est)//' '//trim(pack_hex64(cont(1:n), n))//' '//hex64(z1(1)))

         e2r = 0.0_dp; e2i = 0.0_dp; ip2 = 0; br = 0.0_dp; bi = 0.0_dp; sar = 0.0_dp; sai = 0.0_dp
         call decomc(n, fjac, ldjac, fmas, ldmas, 1, 1, m1, m2, nm1, alphn, betan, e2r(1:lde1,1:nm1), e2i(1:lde1,1:nm1), &
            lde1, ip2, br(1:n), bi(1:n), ier, ijob, mle, mue, mbjac, mbb, mdiag, mdiff, mbdiag, &
            mock_decsolc, mock_decsolcs_safe, sparse_jac(1:nzmax), nzmax, isparse, ia(1:n+1), ja(1:nzmax), &
            sar(1:nzmax), sai(1:nzmax), lcd, cpar_decsol, lrd, rpar_decsol, lid, ipar_decsol)
         call emit_row(u, rc, 'DECOMC', 'j_'//jstr, trim(pack_i32([ier], 1))//' '// &
            trim(pack_hex64(reshape(e2r(1:lde1,1:nm1), [lde1*nm1]), lde1*nm1))//' '// &
            trim(pack_hex64(sar(1:nzmax), nzmax)))

         do i = 1, 4
            z1(i) = 0.01_dp*dble(i); z2(i) = -0.02_dp*dble(i); z3(i) = 0.015_dp*dble(i)
            f1(i) = 0.3_dp*dble(i); f2(i) = -0.2_dp*dble(i); f3(i) = 0.1_dp*dble(i)
         end do
         call slvrad(n, fjac, ldjac, 1, 1, fmas, ldmas, 1, 1, m1, m2, nm1, fac1, alphn, betan, &
            e1, e2r(1:lde1,1:nm1), e2i(1:lde1,1:nm1), lde1, z1, z2, z3, f1, f2, f3, cont, &
            ip1, ip2, iphes, ier, ijob, mle, mue, mbjac, mbb, mdiag, mdiff, mbdiag, &
            mock_decsol, mock_decsols, mock_decsolc, mock_decsolcs_safe, nzmax, isparse, ia(1:n+1), ja(1:nzmax), &
            sa(1:nzmax), sar(1:nzmax), sai(1:nzmax), lcd, cpar_decsol, lrd, rpar_decsol, lid, ipar_decsol)
         call emit_row(u, rc, 'SLVRAD', 'j_'//jstr, trim(pack_i32([ier], 1))//' '// &
            trim(pack_hex64(z1(1:n), n))//' '//trim(pack_hex64(z2(1:n), n))//' '//trim(pack_hex64(z3(1:n), n)))

         call decsol_done(n, fjac, ldjac, fmas, ldmas, 1, 1, m1, m2, nm1, fac1, e1, lde1, ip1, ak, ier, ijob, &
            .false., iphes, mle, mue, mbjac, mbb, mdiag, mdiff, mbdiag, mock_decsol, mock_decsols, mock_decsolblk, &
            0, 0, 0, lblk, dblk, ublk, sparse_jac(1:nzmax), nzmax, isparse, ia(1:n+1), ja(1:nzmax), sa(1:nzmax), &
            lrd, rpar_decsol, lid, ipar_decsol)
         call decsolc_done(n, fjac, ldjac, fmas, ldmas, 1, 1, m1, m2, nm1, alphn, betan, e2r(1:lde1,1:nm1), e2i(1:lde1,1:nm1), &
            lde1, ip2, br(1:n), bi(1:n), ier, ijob, mle, mue, mbjac, mbb, mdiag, mdiff, mbdiag, &
            mock_decsolc, mock_decsolcs_safe, sparse_jac(1:nzmax), nzmax, isparse, ia(1:n+1), ja(1:nzmax), &
            sar(1:nzmax), sai(1:nzmax), lcd, cpar_decsol, lrd, rpar_decsol, lid, ipar_decsol)
         call emit_row(u, rc, 'DCSOL_DONE', 'j_'//jstr, trim(pack_i32([ier], 1)))
      end do

      n = 4; m1 = 0; m2 = 1; nm1 = 4; lde1 = 4; mle = 1; mue = 1; mbjac = 3; mbb = 3; mdiag = 2; mdiff = 0; mbdiag = 2
      e1 => e1_b(1:lde1*n); ip1 => ip1_b(1:n)
      do k = 1, 8
         ijob = jobs_rod(k)
         write (jstr, '(I2.2)') ijob
         e1 = 0.0_dp; ip1 = 0; sa = 0.0_dp; rpar_decsol = 0.0_dp
         call decomr(n, fjac, ldjac, fmas, ldmas, 1, 1, 0, 1, n, fac1, e1, lde1, ip1, ak, ier, ijob, &
            .false., iphes, mle, mue, mbjac, mbb, mdiag, mdiff, mbdiag, &
            mock_decsol, mock_decsols, mock_decsolblk, 0, 0, 0, lblk, dblk, ublk, uf_lblk, uf_dblk, uf_ublk, &
            sparse_jac(1:nzmax), nzmax, isparse, ia(1:n+1), ja(1:nzmax), sa(1:nzmax), lrd, rpar_decsol, lid, ipar_decsol)
         hd = merge(0.0_dp, 0.2_dp, mod(k, 2) == 0)
         ak = 0.0_dp
         call slvrod(n, fjac, ldjac, 1, 1, fmas, ldmas, 1, 1, 0, 1, n, fac1, e1, lde1, ip1, &
            dy, ak, fx, ynew, hd, ijob, k > 2, mle, mue, mbjac, mbb, mdiag, mdiff, mbdiag, &
            mock_decsol, mock_decsols, mock_decsolblk, 0, 0, 0, lblk, dblk, ublk, uf_lblk, uf_dblk, uf_ublk, &
            nzmax, isparse, ia(1:n+1), ja(1:nzmax), sa(1:nzmax), lrd, rpar_decsol, lid, ipar_decsol, ier)
         call emit_row(u, rc, 'SLVROD', 'j_'//jstr, trim(pack_i32([ier], 1))//' '//trim(pack_hex64(ak, 4)))
      end do

      uf_d_b(1:8) = [2.0_dp, 0.1_dp, 0.2_dp, 3.0_dp, 2.5_dp, -0.1_dp, 0.3_dp, 1.5_dp]
      uf_l_b(1:8) = 0.05_dp; uf_u_b(1:8) = -0.05_dp
      call decomr(4, fjac, 4, fmas, 4, 0, 0, 0, 1, 4, fac1, e1, 4, ip1, ak, ier, 1, &
         .false., iphes, 0, 0, 0, 0, 0, 0, 1, mock_decsol, mock_decsols, mock_decsolblk, &
         1, 2, 2, lblk, dblk, ublk, uf_lblk, uf_dblk, uf_ublk, &
         sparse_jac(1:nzmax), nzmax, isparse, ia(1:5), ja(1:nzmax), sa(1:nzmax), lrd, rpar_decsol, lid, ipar_decsol)
      call slvrod(4, fjac, 4, 0, 0, fmas, 4, 0, 0, 0, 1, 4, fac1, e1, 4, ip1, &
         dy, ak, fx, ynew, 0.2_dp, 1, .true., 0, 0, 0, 0, 0, 0, 1, mock_decsol, mock_decsols, mock_decsolblk, &
         1, 2, 2, lblk, dblk, ublk, uf_lblk, uf_dblk, uf_ublk, &
         nzmax, isparse, ia(1:5), ja(1:nzmax), sa(1:nzmax), lrd, rpar_decsol, lid, ipar_decsol, ier)
      call emit_row(u, rc, 'SLVROD', 'blk_2x2', trim(pack_i32([ier], 1))//' '//trim(pack_hex64(ak, 4)))

      deallocate (ipar, ipar_decsol, ak, z1, z2, z3, cont, f1, f2, f3, rpar, rpar_decsol, cpar_decsol)
   end subroutine run_decsol_glue

   subroutine run_newton(u, rc)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      integer :: lw, liw, ierr, nz, nvar, neq, idiag
      real(dp) :: rpar(4), mc, cn, cf, rn, mr
      integer :: ipar(8)
      real(dp), pointer :: p_x(:,:), p_xo(:,:), p_xs(:,:), p_b(:,:), p_eq(:,:), p_dx(:,:)
      real(dp), pointer :: x1(:), xold1(:), xscale1(:), equ1(:), y1(:), work(:), AF1(:), rpar_d(:)
      integer, pointer :: iwork(:), ipar_d(:)
      logical :: conv_f

      call get_newton_work_sizes(1, 1, 2, 3, 2, block_tridiag_dble_matrix_type, lw, liw, ierr)
      call emit_row(u, rc, 'NEWTON_WS', 'get_blk', trim(pack_i32([lw, liw, ierr], 3)))
      call newton_work_sizes(0, 0, 2, 1, 0, square_matrix_type, lw, liw, ierr)
      call emit_row(u, rc, 'NEWTON_WS', 'pub_sq', trim(pack_i32([lw, liw, ierr], 3)))
      call newton_work_sizes(1, 1, 2, 3, 0, banded_matrix_type, lw, liw, ierr)
      call emit_row(u, rc, 'NEWTON_WS', 'pub_band', trim(pack_i32([lw, liw, ierr], 3)))

      allocate (p_x(2, 1), p_xo(2, 1), p_xs(2, 1), p_b(2, 1), p_eq(2, 1), p_dx(2, 1))
      p_x = reshape([1.5_dp, -0.5_dp], [2, 1])
      p_xo = reshape([0.25_dp, -2.5_dp], [2, 1])
      p_xs = reshape([1.0_dp, 2.5_dp], [2, 1])
      p_b = reshape([0.04_dp, -0.12_dp], [2, 1])
      p_eq = reshape([1.0e-3_dp, -4.0e-3_dp], [2, 1])
      p_dx = 0.0_dp; idiag = 1; cf = 0.9_dp; ipar = 0; rpar = 0.0_dp
      call default_set_primaries(2, 1, p_x, 4, rpar, 8, ipar, ierr)
      call emit_row(u, rc, 'NEWT_DEF', 'set_prim', trim(pack_i32([ierr], 1)))
      call default_set_secondaries(1, 4, rpar, 8, ipar, ierr)
      call emit_row(u, rc, 'NEWT_DEF', 'set_sec', trim(pack_i32([ierr], 1)))
      call default_sizeB(1, 2, 1, p_x, p_b, p_xs, mc, cn, 4, rpar, 8, ipar, ierr)
      call emit_row(u, rc, 'NEWT_DEF', 'sizeB', trim(pack_hex64([mc, cn], 2))//' '//trim(pack_i32([ierr], 1)))
      call default_Bdomain(1, 2, 1, p_b, p_x, p_xs, cf, 4, rpar, 8, ipar, ierr)
      call emit_row(u, rc, 'NEWT_DEF', 'Bdom', hex64(cf)//' '//trim(pack_i32([ierr], 1)))
      call default_xdomain(1, 2, 1, p_x, p_dx, p_xo, 4, rpar, 8, ipar, ierr)
      call emit_row(u, rc, 'NEWT_DEF', 'xdom', trim(pack_i32([ierr], 1)))
      call default_size_equ(1, 2, 1, p_eq, rn, mr, 4, rpar, 8, ipar, ierr)
      call emit_row(u, rc, 'NEWT_DEF', 'size_equ', trim(pack_hex64([rn, mr], 2))//' '//trim(pack_i32([ierr], 1)))
      call default_inspectB(1, 2, 1, p_x, p_b, p_xs, 4, rpar, 8, ipar, ierr)
      call emit_row(u, rc, 'NEWT_DEF', 'inspectB', trim(pack_i32([ierr], 1)))
      call emit_row(u, rc, 'NEWT_DEF', 'force', trim(pack_i32([ &
         default_force_another_iter(1, 2, 4, rpar, 8, ipar), &
         default_force_another_iter(2, 2, 4, rpar, 8, ipar)], 2)))
      deallocate (p_x, p_xo, p_xs, p_b, p_eq, p_dx)

      nvar = 2; nz = 1; neq = 2
      call newton_work_sizes(0, 0, nvar, nz, 0, square_matrix_type, lw, liw, ierr)
      allocate (x1(neq), xold1(neq), xscale1(neq), equ1(neq), y1(1), work(lw), iwork(liw), AF1(16), rpar_d(16), ipar_d(4))
      work = 0.0_dp; iwork = 0; AF1 = 0.0_dp; rpar_d = 0.0_dp; ipar_d = 0
      work(r_tol_residual_norm) = 1.0e-12_dp; work(r_tol_max_residual) = 1.0e-12_dp
      x1 = [1.5_dp, 1.5_dp]; xold1 = x1; rpar = [2.0_dp, 0.0_dp, 0.0_dp, 0.0_dp]; ipar = [1, 1, 0, 0, 1, 0, 0, 0]
      call newton(nz, nvar, x1, xold1, square_matrix_type, 0, 0, mock_decsol, null_decsolblk, &
         16, rpar_d, 4, ipar_d, lapack, 1.0e-10_dp, newt_set_primaries, newt_set_secondaries, newt_set_xscale, &
         newt_bdomain, newt_xdomain, newt_eval_equations, default_size_equ, default_sizeB, newt_inspectB, &
         newt_enter_setmatrix, newt_exit_setmatrix, newt_failed_in_setmatrix, newt_force_another, &
         xscale1, equ1, 1, 0, y1, work, lw, iwork, liw, AF1, 4, rpar, 8, ipar, conv_f, ierr)
      call emit_row(u, rc, 'NEWTON', 'sq_analytic', &
         trim(pack_i32([merge(1, 0, conv_f), ierr, iwork(i_num_solves), iwork(i_num_jacobians), ipar(3:7)], 9))//' '// &
         trim(pack_hex64([x1(1), x1(2), equ1(1), equ1(2)], 4)))
      deallocate (x1, xold1, xscale1, equ1, y1, work, iwork, AF1, rpar_d, ipar_d)

      nvar = 2; nz = 3; neq = 6
      call get_newton_work_sizes(0, 0, nvar, nz, 0, block_tridiag_dble_matrix_type, lw, liw, ierr)
      allocate (x1(neq), xold1(neq), xscale1(neq), equ1(neq), y1(1), work(lw), iwork(liw), AF1(3*nvar*neq), rpar_d(64), ipar_d(16))
      work = 0.0_dp; iwork = 0; AF1 = 0.0_dp; rpar_d = 0.0_dp; ipar_d = 0
      work(r_tol_residual_norm) = 1.0e-11_dp; work(r_tol_max_residual) = 1.0e-11_dp
      x1 = [1.0_dp, 0.5_dp, 1.1_dp, 0.6_dp, 1.2_dp, 0.7_dp]; xold1 = x1
      rpar = [1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp]; ipar = [2, 0, 0, 0, 2, 0, 0, 0]
      call do_newton_wrapper(nz, nvar, x1, xold1, block_tridiag_dble_matrix_type, 0, 0, mock_decsol, mock_decsolblk, &
         64, rpar_d, 16, ipar_d, lapack, 1.0e-10_dp, newt_set_primaries, newt_set_secondaries, newt_set_xscale, &
         newt_bdomain, newt_xdomain, newt_eval_equations, default_size_equ, default_sizeB, newt_inspectB, &
         newt_enter_setmatrix, newt_exit_setmatrix, newt_failed_in_setmatrix, newt_force_another, &
         xscale1, equ1, 3, 0, y1, work, lw, iwork, liw, AF1, 4, rpar, 8, ipar, conv_f, ierr)
      call emit_row(u, rc, 'NEWTON', 'blk_numjac', &
         trim(pack_i32([merge(1, 0, conv_f), ierr, iwork(i_num_solves), iwork(i_num_jacobians)], 4))//' '// &
         trim(pack_hex64(x1, 6))//' '//trim(pack_hex64(equ1, 6)))

      work = 0.0_dp; iwork = 0; AF1 = 0.0_dp; rpar_d = 0.0_dp; ipar_d = 0
      work(r_tol_residual_norm) = 1.0e-11_dp; work(r_tol_max_residual) = 1.0e-11_dp
      x1 = [1.0_dp, 0.5_dp, 1.1_dp, 0.6_dp, 1.2_dp, 0.7_dp]; xold1 = x1
      rpar = [1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp]; ipar = [2, 1, 0, 0, 2, 0, 0, 0]
      call do_newton_wrapper(nz, nvar, x1, xold1, block_tridiag_dble_matrix_type, 0, 0, mock_decsol, mock_decsolblk, &
         64, rpar_d, 16, ipar_d, lapack, 1.0e-10_dp, newt_set_primaries, newt_set_secondaries, newt_set_xscale, &
         newt_bdomain, newt_xdomain, newt_eval_equations, default_size_equ, default_sizeB, newt_inspectB, &
         newt_enter_setmatrix, newt_exit_setmatrix, newt_failed_in_setmatrix, newt_force_another, &
         xscale1, equ1, 3, 0, y1, work, lw, iwork, liw, AF1, 4, rpar, 8, ipar, conv_f, ierr)
      call emit_row(u, rc, 'NEWTON', 'blk_analytic', &
         trim(pack_i32([merge(1, 0, conv_f), ierr, iwork(i_num_solves), iwork(i_num_jacobians)], 4))//' '// &
         trim(pack_hex64(x1, 6))//' '//trim(pack_hex64(equ1, 6)))
      deallocate (x1, xold1, xscale1, equ1, y1, work, iwork, AF1, rpar_d, ipar_d)

      nvar = 2; nz = 3; neq = 6
      call get_newton_work_sizes(3, 3, nvar, nz, 0, banded_matrix_type, lw, liw, ierr)
      allocate (x1(neq), xold1(neq), xscale1(neq), equ1(neq), y1(1), work(lw), iwork(liw), AF1(10*neq), rpar_d(16), ipar_d(4))
      work = 0.0_dp; iwork = 0; AF1 = 0.0_dp; rpar_d = 0.0_dp; ipar_d = 0
      work(r_tol_residual_norm) = 1.0e-11_dp; work(r_tol_max_residual) = 1.0e-11_dp
      x1 = [1.0_dp, 0.5_dp, 1.1_dp, 0.6_dp, 1.2_dp, 0.7_dp]; xold1 = x1
      rpar = [1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp]; ipar = [2, 0, 0, 0, 0, 0, 0, 0]
      call do_newton(nz, nvar, x1, xold1, AF1, 10, neq, banded_matrix_type, 3, 3, mock_decsol, mock_decsolblk, &
         16, rpar_d, 4, ipar_d, 1.0e-10_dp, newt_set_primaries, newt_set_secondaries, newt_set_xscale, &
         default_Bdomain, default_xdomain, newt_eval_equations, default_size_equ, default_sizeB, default_inspectB, &
         newt_enter_setmatrix, newt_exit_setmatrix, newt_failed_in_setmatrix, default_force_another_iter, &
         xscale1, equ1, 3, 0, y1, work, lw, iwork, liw, 4, rpar, 8, ipar, conv_f, ierr)
      call emit_row(u, rc, 'NEWTON', 'banded_numjac', &
         trim(pack_i32([merge(1, 0, conv_f), ierr, iwork(i_num_solves), iwork(i_num_jacobians)], 4))//' '// &
         trim(pack_hex64(x1, 6)))
      deallocate (x1, xold1, xscale1, equ1, y1, work, iwork, AF1, rpar_d, ipar_d)
   end subroutine run_newton

   subroutine run_bobyqa_newuoa_simplex(u, rc)
      integer, intent(in) :: u
      integer, intent(inout) :: rc
      real(dp) :: x(3), xl(3), xu(3), w(512)
      real(dp) :: xbase(3), xpt(7, 3), fval(7), xopt(3), gopt(3), hq(6), pq(7), &
         bmat(10, 3), zmat(7, 3), sl(3), su(3), xnew(3), xalt(3), d(3), vlag(10), &
         glag(3), hcol(7), wv(30), ptsaux(2, 3), ptsid(7), gnew(3), xbdi(3), s_v(3), hs(3), hred(3)
      real(dp) :: xpt_n(7, 3), gq_n(3), hq_n(6), pq_n(7), step_n(3), d_n(3), g_n(3), hd_n(3), hs_n(3)
      real(dp) :: bmat_n(10, 3), zmat_n(7, 3), xopt_n(3), hcol_n(7), gc_n(3), gd_n(3), s_n(3), wv_n(30), vlag_n(10)
      real(dp) :: alpha, cauchy, dsq, crvmin, beta, denom, s_rhob, s_rhoe, s_del, s_maxv, s_stp
      integer :: n, npt, ndim, nptm, nf, kopt, idz, i, j, k, ierr, knew_c, ipr_c, maxf_c
      integer, pointer :: ipar(:)
      real(dp), pointer :: rpar(:)
      real(dp) :: sim_x(2), sim_xf(2), sim_xl(2), sim_xu(2), sim_smplx(2, 3), sim_farr(3), sim_fmin
      integer :: op_c, seed_s, num_it, num_ev, num_ars, acc_ars, simp_ierr
      character(len=64) :: info_s

      n = 2; npt = 5; x(1:2) = [0.8_dp, -0.7_dp]; xl(1:2) = [-1.0_dp, -1.0_dp]; xu(1:2) = [0.05_dp, 0.5_dp]
      w = 0.0_dp
      call bobyqa(n, npt, x(1:n), xl(1:n), xu(1:n), 0.25_dp, 1.0e-8_dp, 0, 200, w, calfun_quad_bound, 1.0e99_dp)
      call emit_row(u, rc, 'BOBYQA', 'quad_2d_pub', trim(pack_hex64(x(1:2), 2)))

      x(1:2) = [-0.5_dp, 0.5_dp]; xl(1:2) = [-1.2_dp, -1.2_dp]; xu(1:2) = [1.2_dp, 1.2_dp]; w = 0.0_dp
      call do_bobyqa(2, 6, x(1:2), xl(1:2), xu(1:2), 0.2_dp, 1.0e-7_dp, 0, 400, w, calfun_rosen_mod, 1.0e99_dp)
      call emit_row(u, rc, 'BOBYQA', 'rosen_2d_do', trim(pack_hex64(x(1:2), 2)))

      n = 3; npt = 7; ndim = npt + n; nptm = npt - n - 1
      xl = -1.5_dp; xu = 1.5_dp; x = [0.2_dp, -0.3_dp, 0.1_dp]
      xbase = 0.0_dp; xpt = 0.0_dp; fval = 0.0_dp; gopt = 0.0_dp; hq = 0.0_dp; pq = 0.0_dp
      bmat = 0.0_dp; zmat = 0.0_dp; sl = 0.0_dp; su = 0.0_dp
      do j = 1, n
         sl(j) = xl(j) - x(j); su(j) = xu(j) - x(j)
      end do
      ipr_c = 0; maxf_c = 100; s_rhob = 0.25_dp
      call prelim(n, npt, x, xl, xu, s_rhob, ipr_c, maxf_c, xbase, xpt, fval, gopt, hq, pq, bmat, zmat, ndim, sl, su, nf, kopt, calfun_quad_bound)
      call emit_row(u, rc, 'BOBYQA_U', 'prelim', trim(pack_i32([nf, kopt], 2))//' '// &
         trim(pack_hex64(fval, npt))//' '//trim(pack_hex64(gopt, n))//' '//trim(pack_hex64(reshape(bmat, [ndim*n]), ndim*n)))

      xopt = xpt(kopt, :); xnew = 0.0_dp; xalt = 0.0_dp; glag = 0.0_dp; hcol = 0.0_dp; wv = 0.0_dp
      knew_c = 4; s_stp = 0.2_dp
      call altmov(n, npt, xpt, xopt, bmat, zmat, ndim, sl, su, kopt, knew_c, s_stp, xnew, xalt, alpha, cauchy, glag, hcol, wv(1:2*n))
      call emit_row(u, rc, 'BOBYQA_U', 'altmov', trim(pack_hex64([alpha, cauchy], 2))//' '// &
         trim(pack_hex64(xnew, n))//' '//trim(pack_hex64(xalt, n)))

      xnew = 0.0_dp; d = 0.0_dp; gnew = 0.0_dp; xbdi = 0.0_dp; s_v = 0.0_dp; hs = 0.0_dp; hred = 0.0_dp
      s_del = 0.15_dp
      call trsbox(n, npt, xpt, xopt, gopt, hq, pq, sl, su, s_del, xnew, d, gnew, xbdi, s_v, hs, hred, dsq, crvmin)
      call emit_row(u, rc, 'BOBYQA_U', 'trsbox', trim(pack_hex64([dsq, crvmin], 2))//' '// &
         trim(pack_hex64(xnew, n))//' '//trim(pack_hex64(d, n)))

      vlag = 0.0_dp; ptsaux = 0.0_dp; ptsid = 0.0_dp; wv = 0.0_dp
      ipr_c = 0; maxf_c = 200; s_del = 0.1_dp
      call rescue(n, npt, xl, xu, ipr_c, maxf_c, xbase, xpt, fval, xopt, gopt, hq, pq, bmat, zmat, ndim, sl, su, &
         nf, s_del, kopt, vlag, ptsaux, ptsid, wv(1:ndim+npt), calfun_quad_bound)
      call emit_row(u, rc, 'BOBYQA_U', 'rescue', trim(pack_i32([nf, kopt], 2))//' '// &
         trim(pack_hex64(fval, npt))//' '//trim(pack_hex64(ptsid, npt)))

      do i = 1, ndim
         vlag(i) = 0.2_dp*g_det(i + 50)
      end do
      vlag(5) = 1.0_dp; beta = -0.35_dp; denom = 1.25_dp; wv = 0.0_dp; knew_c = 5
      call bobyqa_update(n, npt, bmat, zmat, ndim, vlag, beta, denom, knew_c, wv(1:ndim))
      call emit_row(u, rc, 'BOBYQA_U', 'update', trim(pack_hex64(reshape(bmat, [ndim*n]), ndim*n))//' '// &
         trim(pack_hex64(reshape(zmat, [npt*nptm]), npt*nptm)))

      x = [0.3_dp, -0.4_dp, 0.2_dp]; sl = xl - x; su = xu - x; w = 0.0_dp
      s_rhob = 0.2_dp; s_rhoe = 1.0e-6_dp; ipr_c = 0; maxf_c = 120; s_maxv = 1.0e99_dp
      call bobyqb(n, npt, x, xl, xu, s_rhob, s_rhoe, ipr_c, maxf_c, xbase, xpt, fval, xopt, gopt, hq, pq, &
         bmat, zmat, ndim, sl, su, xnew, xalt, d, vlag, w(1:3*ndim), calfun_quad_bound, s_maxv)
      call emit_row(u, rc, 'BOBYQA_U', 'bobyqb', trim(pack_hex64(x, n))//' '//hex64(fval(1)))

      do j = 1, n
         do k = 1, npt
            xpt_n(k, j) = g_det(k + 10*j)
         end do
         xopt_n(j) = xpt_n(2, j)
         gq_n(j) = 0.3_dp*g_det(j + 20)
         do i = 1, ndim
            bmat_n(i, j) = 0.1_dp*g_det(3*i + 7*j + 200)
         end do
      end do
      do j = 1, nptm
         do k = 1, npt
            zmat_n(k, j) = g_det(5*k + 11*j + 400)
         end do
      end do
      do i = 1, 6
         hq_n(i) = 0.2_dp*g_det(i + 90)
      end do
      do k = 1, npt
         pq_n(k) = 0.15_dp*g_det(k + 130)
      end do
      idz = 1; d_n = 0.0_dp; hcol_n = 0.0_dp; gc_n = 0.0_dp; gd_n = 0.0_dp; s_n = 0.0_dp; wv_n = 0.0_dp
      knew_c = 5; s_del = 0.3_dp
      call biglag(n, npt, xopt_n, xpt_n, bmat_n, zmat_n, idz, ndim, knew_c, s_del, d_n, alpha, hcol_n, gc_n, gd_n, s_n, wv_n(1:n))
      call emit_row(u, rc, 'NEWUOA_U', 'biglag', hex64(alpha)//' '//trim(pack_hex64(d_n, n)))

      step_n = 0.0_dp; d_n = 0.0_dp; g_n = 0.0_dp; hd_n = 0.0_dp; hs_n = 0.0_dp
      s_del = 0.25_dp
      call trsapp(n, npt, xopt_n, xpt_n, gq_n, hq_n, pq_n, s_del, step_n, d_n, g_n, hd_n, hs_n, crvmin)
      call emit_row(u, rc, 'NEWUOA_U', 'trsapp', hex64(crvmin)//' '//trim(pack_hex64(step_n, n)))

      do i = 1, ndim
         vlag_n(i) = 0.2_dp*g_det(i + 50)
      end do
      vlag_n(5) = 1.0_dp; idz = 1; wv_n = 0.0_dp; beta = -0.4_dp; knew_c = 5
      call newuoa_update(n, npt, bmat_n, zmat_n, idz, ndim, vlag_n, beta, knew_c, wv_n(1:ndim))
      call emit_row(u, rc, 'NEWUOA_U', 'update', trim(pack_i32([idz], 1))//' '// &
         trim(pack_hex64(reshape(bmat_n, [ndim*n]), ndim*n))//' '//trim(pack_hex64(reshape(zmat_n, [npt*nptm]), npt*nptm)))

      x = [0.4_dp, -0.5_dp, 0.3_dp]; w = 0.0_dp
      s_rhob = 0.2_dp; s_rhoe = 1.0e-6_dp; ipr_c = 0; maxf_c = 120; s_maxv = 1.0e99_dp
      call newuob(n, npt, x, s_rhob, s_rhoe, ipr_c, maxf_c, xbase, xopt_n, xnew, xpt_n, fval, &
         gq_n, hq_n, pq_n, bmat_n, zmat_n, ndim, d_n, vlag_n, w(1:100), calfun_rosen_mod, s_maxv)
      call emit_row(u, rc, 'NEWUOA_U', 'newuob', trim(pack_hex64(x, n))//' '//hex64(fval(1)))

      do op_c = -1, 10
         info_s = ''
         call simplex_info_str(op_c, info_s, ierr)
         call emit_row(u, rc, 'SIMPLEX', 'info_'//trim(pack_i32([op_c], 1)), &
            trim(pack_i32([ierr], 1))//' "'//trim(info_s)//'"')
      end do
      allocate (rpar(4), ipar(4))
      rpar = 0.0_dp; ipar = 0
      sim_x = [-1.2_dp, 1.0_dp]; sim_xl = [-5.0_dp, -5.0_dp]; sim_xu = [5.0_dp, 5.0_dp]
      sim_smplx = 0.0_dp; sim_farr = 0.0_dp; sim_xf = 0.0_dp; seed_s = 12345
      call nm_simplex(2, sim_xl, sim_xu, sim_x, sim_xf, sim_fmin, sim_smplx, sim_farr, .false., &
         nm_rosen_fcn, 1.0e-8_dp, 1.0e-8_dp, 200, 400, 0.0_dp, .true., .false., seed_s, &
         1.0_dp, 2.0_dp, 0.5_dp, 0.5_dp, 4, rpar, 4, ipar, &
         num_it, num_ev, num_ars, acc_ars, simp_ierr)
      call emit_row(u, rc, 'SIMPLEX', 'nm_rosen', &
         trim(pack_i32([num_it, num_ev, num_ars, acc_ars, simp_ierr, ipar(1)], 6))//' '// &
         trim(pack_hex64([sim_xf(1), sim_xf(2), sim_fmin], 3)))
      sim_x = [-1.2_dp, 1.0_dp]; ipar = 0; sim_smplx = 0.0_dp; sim_farr = 0.0_dp; sim_xf = 0.0_dp; seed_s = 98765
      call do_simplex(2, sim_xl, sim_xu, sim_x, sim_xf, sim_fmin, sim_smplx, sim_farr, .false., &
         nm_rosen_fcn, 1.0e-6_dp, 1.0e-6_dp, 150, 300, 1.0_dp, .true., .true., seed_s, &
         1.0_dp, 2.0_dp, 0.5_dp, 0.5_dp, 4, rpar, 4, ipar, &
         num_it, num_ev, num_ars, acc_ars, simp_ierr)
      call emit_row(u, rc, 'SIMPLEX', 'do_rosen', &
         trim(pack_i32([num_it, num_ev, num_ars, acc_ars, simp_ierr, seed_s], 6))//' '// &
         trim(pack_hex64([sim_xf(1), sim_xf(2), sim_fmin], 3)))
      deallocate (rpar, ipar)
   end subroutine run_bobyqa_newuoa_simplex

end module num_r2_drivers


program gen_num_r2_oracles
   use, intrinsic :: iso_fortran_env, only: f90_compiler_version => compiler_version
   use const_lib, only: const_init
   use math_lib, only: MATH_BACKEND, math_init
   use num_r2_acc_sum
   use num_r2_acc_adr
   use num_r2_drivers
   implicit none

   character(len=512) :: mesa_dir, data_root, out_path, sdk_ver, mesa_ver, fflags_str, arg1
   integer :: ierr, u, rc, nargs

   call get_environment_variable('MESA_DIR', mesa_dir)
   if (len_trim(mesa_dir) == 0) stop 'MESA_DIR must be set'
   call get_environment_variable('ORACLE_DATA_DIR', data_root)
   if (len_trim(data_root) == 0) data_root = mesa_dir
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('ORACLE_FFLAGS', fflags_str)

   nargs = command_argument_count()
   arg1 = ''
   if (nargs >= 1) call get_command_argument(1, arg1)
   out_path = arg1
   if (len_trim(out_path) == 0) out_path = 'mesa_26_4_1_num_r2_oracles.tsv'

   ierr = 0
   call const_init(data_root, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()

   mesa_ver = 'unknown'
   open(newunit=u, file=trim(mesa_dir)//'/data/version_number', status='old', action='read', iostat=ierr)
   if (ierr == 0) then
      read(u, '(A)', iostat=ierr) mesa_ver
      close(u)
   end if

   open(newunit=u, file=trim(out_path), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'failed to open output TSV'

   rc = 0
   write(u, '(A)') '# SPYRES upstream Fortran MESA 26.4.1 num Round-2-A grid and unit hex oracles'
   write(u, '(A)') '# mesa_version_number=' // trim(adjustl(mesa_ver))
   write(u, '(A)') '# mesa_git_tag=26.4.1'
   write(u, '(A)') '# mesa_git_commit=c8c202662922a22b3efefa824473ad615c623afd'
   write(u, '(A)') '# mesasdk_version=' // trim(adjustl(sdk_ver))
   write(u, '(A)') '# math_backend=' // trim(MATH_BACKEND)
   write(u, '(A)') '# compiler=' // trim(f90_compiler_version())
   write(u, '(A)') '# fflags=' // trim(adjustl(fflags_str))

   call run_acc_sum(u, rc)
   call run_acc_adr(u, rc)
   call run_search_qsort(u, rc)
   call run_random_utils(u, rc)
   call run_quadrature_rk(u, rc)
   call run_root_solout(u, rc)
   call run_ode_explicit(u, rc)
   call run_ros_implicit(u, rc)
   call run_decsol_glue(u, rc)
   call run_newton(u, rc)
   call run_bobyqa_newuoa_simplex(u, rc)

   write(u, '(A,I0)') '# record_count=', rc
   close(u)
   write(*, '(A,I0)') 'wrote num_r2_oracles records=', rc
end program gen_num_r2_oracles
