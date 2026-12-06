! SPDX-License-Identifier: GPL-3.0-or-later
!
! simplex_op_code oracle driver (Issue #1121).
!
! Links MESA 26.4.1's built libnum.a and probes num_lib::simplex_op_code across
! exact tokens, case folding (StrLowCase), trailing/leading ASCII spaces,
! non-space ASCII whitespace/control bytes, empty strings, unknown/UTF-8
! inputs, and >=64-byte truncation via `character(len=64) :: option`.

program simplex_op_code_oracle
   use iso_fortran_env, only: compiler_version
   use num_lib, only: simplex_op_code
   use math_lib, only: math_init, MATH_BACKEND
   implicit none

   integer :: iout = 20
   integer :: nargs, ierr
   character(len=256) :: outfile, mesa_version_file, mesa_version, sdk_version
   character(len=512) :: compiler

   nargs = command_argument_count()
   if (nargs /= 2) stop 'usage: simplex_op_code_oracle <outfile> <mesa_version_file>'
   call get_command_argument(1, outfile)
   call get_command_argument(2, mesa_version_file)
   open (unit=21, file=trim(mesa_version_file), status='old', action='read')
   read (21, '(A)') mesa_version
   close (21)
   call get_environment_variable('MESASDK_VERSION', sdk_version)
   compiler = compiler_version()

   call math_init()

   open (unit=iout, file=trim(outfile), status='replace', action='write', iostat=ierr)
   if (ierr /= 0) stop 'cannot open output'

   write (iout, '(A)') '# simplex_op_code oracle: hex-encoded input bytes and returned (op_code, ierr)'
   write (iout, '(A)') '# MESA version: '//trim(mesa_version)
   write (iout, '(A)') '# compiler: '//trim(compiler)
   write (iout, '(A)') '# MESA SDK: '//trim(sdk_version)
   write (iout, '(A)') '# math backend: '//trim(MATH_BACKEND)

   ! Exact canonical tokens
   call run_case('exact_initial', 'initial')
   call run_case('exact_reflect', 'reflect')
   call run_case('exact_expand', 'expand')
   call run_case('exact_inside', 'inside')
   call run_case('exact_outside', 'outside')
   call run_case('exact_random', 'random')
   call run_case('exact_shrink', 'shrink')

   ! Uppercase and mixed-case labels (StrLowCase folds ASCII A-Z -> a-z)
   call run_case('upper_initial', 'INITIAL')
   call run_case('upper_reflect', 'REFLECT')
   call run_case('mixed_expand', 'Expand')
   call run_case('mixed_inside', 'iNsIdE')
   call run_case('mixed_outside', 'OuTsIdE')
   call run_case('mixed_random', 'rAnDoM')
   call run_case('mixed_shrink', 'ShRiNk')

   ! Trailing ASCII spaces (' ', 0x20)
   call run_case('trail_space_1', 'initial ')
   call run_case('trail_spaces_10', 'reflect          ')
   call run_case('trail_spaces_to_64', 'expand'//repeat(' ', 58))
   call run_case('trail_spaces_over_64', 'outside'//repeat(' ', 70))

   ! Leading ASCII spaces (' ', 0x20) - rejected by Fortran ==
   call run_case('lead_space_1', ' initial')
   call run_case('lead_spaces_5', '     reflect')
   call run_case('both_spaces', ' expand ')

   ! Non-space ASCII control / whitespace bytes (trailing, leading, standalone)
   call run_case('trail_tab', 'initial'//achar(9))
   call run_case('trail_lf', 'initial'//achar(10))
   call run_case('trail_cr', 'initial'//achar(13))
   call run_case('trail_crlf', 'reflect'//achar(13)//achar(10))
   call run_case('trail_space_then_tab', 'expand '//achar(9))
   call run_case('trail_vt', 'inside'//achar(11))
   call run_case('trail_ff', 'outside'//achar(12))
   call run_case('trail_nul', 'random'//achar(0))
   call run_case('lead_tab', achar(9)//'initial')
   call run_case('lead_lf', achar(10)//'reflect')
   call run_case('lead_cr', achar(13)//'shrink')
   call run_case('only_tab', achar(9))
   call run_case('only_lf', achar(10))
   call run_case('only_cr', achar(13))

   ! Empty and space-only strings
   call run_case('empty_len0', '')
   call run_case('space_len1', ' ')
   call run_case('spaces_len8', '        ')
   call run_case('spaces_len65', repeat(' ', 65))

   ! Unknown, prefix/suffix, internal whitespace, UTF-8 / non-ASCII bytes
   call run_case('unknown_word', 'unknown')
   call run_case('prefix_init', 'init')
   call run_case('suffix_initial2', 'initial2')
   call run_case('internal_space', 'in side')
   call run_case('trail_utf8_eacute', 'initial'//achar(195)//achar(169))
   call run_case('trail_utf8_nbsp', 'initial'//achar(194)//achar(160))
   call run_case('kelvin_sign_k', 'shrin'//achar(226)//achar(132)//achar(170))

   ! >=64-byte truncation cases (`character(len=64) :: option`)
   call run_case('trunc64_match_x_at_65', 'initial'//repeat(' ', 57)//'x')
   call run_case('trunc64_match_tab_at_65', 'REFLECT'//repeat(' ', 57)//achar(9))
   call run_case('trunc64_match_junk_at_65', 'expand'//repeat(' ', 58)//'junk')
   call run_case('trunc64_fail_x_at_64', 'initial'//repeat(' ', 56)//'x')
   call run_case('trunc64_fail_xyz_at_64', 'initial'//repeat(' ', 56)//'xyz')
   call run_case('trunc64_fail_spaces64_initial', repeat(' ', 64)//'initial')
   call run_case('trunc64_fail_long_unknown', repeat('a', 70))
   call run_case('trunc64_fail_utf8_straddle_64', 'inside'//repeat(' ', 57)//achar(195)//achar(169))
   call run_case('trunc64_match_utf8_after_64', 'outside'//repeat(' ', 57)//achar(195)//achar(169))

   close (iout)

contains

   subroutine run_case(name, input_str)
      character(len=*), intent(in) :: name
      character(len=*), intent(in) :: input_str
      integer :: op_code, local_ierr, i, nlen

      local_ierr = 0
      op_code = simplex_op_code(input_str, local_ierr)
      nlen = len(input_str)

      write (iout, '(A,1X,A,1X,I0,1X)', advance='no') 'CASE', trim(name), nlen
      if (nlen == 0) then
         write (iout, '(A)', advance='no') '-'
      else
         do i = 1, nlen
            write (iout, '(Z2.2)', advance='no') iachar(input_str(i:i))
         end do
      end if
      write (iout, '(1X,I0,1X,I0)') op_code, local_ierr
      write (*, '(A,1X,I0,1X,I0,1X,I0)') trim(name), nlen, op_code, local_ierr
   end subroutine run_case

end program simplex_op_code_oracle
