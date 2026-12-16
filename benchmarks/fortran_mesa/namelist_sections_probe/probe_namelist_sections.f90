! SPDX-License-Identifier: GPL-3.0-or-later
! Standalone gfortran Fortran namelist semantics oracle (#562).
! Exercises whole-array sections, triplets, negative strides, 0-based
! bounds, repeat counts, null items, whitespace separators, `&end`, bare `&`,
! quoted `&`, and runtime error behavior on MESA SDK's gfortran.
program probe_namelist_sections
    implicit none

    call case_whole_slice()
    call case_unsubscripted_scalar()
    call case_real_slice_single()
    call case_range_partial()
    call case_row2_open_col_single()
    call case_row2_open_col_pair()
    call case_col_major_2d_slice()
    call case_point_multi()
    call case_range_open_upper()
    call case_repeat_and_null()
    call case_empty_rhs()
    call case_leading_null()
    call case_repeated_null()
    call case_strided_pos()
    call case_strided_neg()
    call case_slice_overflow_err()
    call case_zero_based_slice()
    call case_end_terminator_zero_based()
    call case_bare_amp_err()
    call case_space_sep_slash()
    call case_inverted_slice_err()
    call case_inverted_slice_empty_err()
    call case_implicit_start_pair()
    call case_quoted_amp_literal()
    call case_logical_slice_single()
    call case_logical_repeat_slice()
    call case_multiline_comments()

contains

    subroutine run_nml_case(name, lines)
        character(len=*), intent(in) :: name
        character(len=*), intent(in) :: lines(:)
        integer :: a(5), b(5), c(2,3), d(6), z(0:3)
        double precision :: x(5)
        logical :: l(4)
        character(len=16) :: s
        namelist /p/ a, b, c, d, z, x, l, s
        integer :: u, ios, i

        a = -99
        b = -99
        c = -99
        d = -99
        z = -99
        x = -99.0d0
        l = .false.
        s = 'unset'

        open(newunit=u, status='scratch', form='formatted', action='readwrite')
        do i = 1, size(lines)
            write(u, '(A)') trim(lines(i))
        end do
        rewind(u)
        read(u, nml=p, iostat=ios)
        close(u)

        write(*, '(A,1X,A,1X,I0)', advance='no') 'CASE', trim(name), ios
        if (any(a /= -99)) write(*, '(" a=",5(I0,:,","))', advance='no') a
        if (any(b /= -99)) write(*, '(" b=",5(I0,:,","))', advance='no') b
        if (any(c /= -99)) then
            write(*, '(" c=",6(I0,:,","))', advance='no') c(1,1), c(2,1), c(1,2), c(2,2), c(1,3), c(2,3)
        end if
        if (any(d /= -99)) write(*, '(" d=",6(I0,:,","))', advance='no') d
        if (any(z /= -99)) write(*, '(" z0=",4(I0,:,","))', advance='no') z(0:3)
        if (any(x /= -99.0d0)) write(*, '(" x=",5(I0,:,","))', advance='no') nint(x)
        if (any(l)) write(*, '(" l=",4(L1,:,","))', advance='no') l
        if (trim(s) /= 'unset') write(*, '(" s=",A)', advance='no') "'" // trim(s) // "'"
        write(*, *)
    end subroutine run_nml_case

    subroutine case_whole_slice()
        call run_nml_case('whole_slice', [character(len=64) :: '&p a(:) = 5 /'])
    end subroutine

    subroutine case_unsubscripted_scalar()
        call run_nml_case('unsubscripted_scalar', [character(len=64) :: '&p a = 99 /'])
    end subroutine

    subroutine case_real_slice_single()
        call run_nml_case('real_slice_single', [character(len=64) :: '&p x(2:3) = 5 /'])
    end subroutine

    subroutine case_range_partial()
        call run_nml_case('range_partial', [character(len=64) :: '&p b(2:4) = 1, 2 /'])
    end subroutine

    subroutine case_row2_open_col_single()
        call run_nml_case('row2_open_col_single', [character(len=64) :: '&p c(2,:) = 7 /'])
    end subroutine

    subroutine case_row2_open_col_pair()
        call run_nml_case('row2_open_col_pair', [character(len=64) :: '&p c(2,:) = 7, 8 /'])
    end subroutine

    subroutine case_col_major_2d_slice()
        call run_nml_case('col_major_2d_slice', [character(len=64) :: '&p c(1:2,1:2) = 11, 12, 13 /'])
    end subroutine

    subroutine case_point_multi()
        call run_nml_case('point_multi', [character(len=64) :: '&p a(3) = 1, 2 /'])
    end subroutine

    subroutine case_range_open_upper()
        call run_nml_case('range_open_upper', [character(len=64) :: '&p a(3:) = 1, 2 /'])
    end subroutine

    subroutine case_repeat_and_null()
        call run_nml_case('repeat_and_null', [character(len=64) :: '&p d = 3*4, , 8 /'])
    end subroutine

    subroutine case_empty_rhs()
        call run_nml_case('empty_rhs', [character(len=64) :: '&p a = /'])
    end subroutine

    subroutine case_leading_null()
        call run_nml_case('leading_null', [character(len=64) :: '&p a = , 2 /'])
    end subroutine

    subroutine case_repeated_null()
        call run_nml_case('repeated_null', [character(len=64) :: '&p a = 2*, 9 /'])
    end subroutine

    subroutine case_strided_pos()
        call run_nml_case('strided_pos', [character(len=64) :: '&p a(2:5:2) = 10, 20 /'])
    end subroutine

    subroutine case_strided_neg()
        call run_nml_case('strided_neg', [character(len=64) :: '&p a(5:2:-1) = 10, 20 /'])
    end subroutine

    subroutine case_slice_overflow_err()
        call run_nml_case('slice_overflow_err', [character(len=64) :: '&p a(2:3) = 1, 2, 3 /'])
    end subroutine

    subroutine case_zero_based_slice()
        call run_nml_case('zero_based_slice', [character(len=64) :: '&p z(:) = 9 /'])
    end subroutine

    subroutine case_end_terminator_zero_based()
        call run_nml_case('end_terminator_zero_based', [character(len=64) :: '&p z = 9, 8 &end'])
    end subroutine

    subroutine case_bare_amp_err()
        call run_nml_case('bare_amp_err', [character(len=64) :: '&p a = 1 2 3 &'])
    end subroutine

    subroutine case_space_sep_slash()
        call run_nml_case('space_sep_slash', [character(len=64) :: '&p a = 1 2 3 /'])
    end subroutine

    subroutine case_inverted_slice_err()
        call run_nml_case('inverted_slice_err', [character(len=64) :: '&p a(4:2) = 1 /'])
    end subroutine

    subroutine case_inverted_slice_empty_err()
        call run_nml_case('inverted_slice_empty_err', [character(len=64) :: '&p a(4:2) = /'])
    end subroutine

    subroutine case_implicit_start_pair()
        call run_nml_case('implicit_start_pair', [character(len=64) :: '&p a(:3) = 7, 8 /'])
    end subroutine

    subroutine case_quoted_amp_literal()
        call run_nml_case('quoted_amp_literal', [character(len=64) :: "&p s = 'foo &' /"])
    end subroutine

    subroutine case_logical_slice_single()
        call run_nml_case('logical_slice_single', [character(len=64) :: '&p l(:) = .true. /'])
    end subroutine

    subroutine case_logical_repeat_slice()
        call run_nml_case('logical_repeat_slice', [character(len=64) :: '&p l(2:4) = 2*.true. /'])
    end subroutine

    subroutine case_multiline_comments()
        call run_nml_case('multiline_comments', [character(len=64) :: &
            '&p ! open group     ', &
            '  a = 10            ', &
            '      20 ! second   ', &
            "  s = 'a!b'         ", &
            '&END                '])
    end subroutine

end program probe_namelist_sections
