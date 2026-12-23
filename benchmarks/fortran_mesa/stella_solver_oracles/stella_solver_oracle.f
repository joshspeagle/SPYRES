      PROGRAM STELLA_SOLVER_ORACLE
C     SPDX-License-Identifier: GPL-3.0-or-later
C     Reference oracle driver for MESA 26.4.1 STELLA S1c-1 sparse LU
C     solver (m28y12, m28aux, f01br{q..z}, p01abf/z, x04{aa,ab,ba}f) and
C     utilities (words, burnc, vtimef90). Writes only non-UB outputs as
C     IEEE-754 hex bit patterns and exact integer/string records.
      IMPLICIT NONE
      CHARACTER*512 OUTPATH
      INTEGER U

      OUTPATH = 'mesa_26_4_1_stella_solver.hex'
      IF (COMMAND_ARGUMENT_COUNT() .GE. 1) THEN
         CALL GET_COMMAND_ARGUMENT(1, OUTPATH)
      END IF

      U = 20
      OPEN(UNIT=U, FILE=TRIM(OUTPATH), STATUS='REPLACE', ACTION='WRITE')
      WRITE(U, '(A)') '# MESA 26.4.1 STELLA S1c-1 Solver Oracle'
      WRITE(U, '(A)') '# MESA release: 26.4.1 (r26.4.1)'
      WRITE(U, '(A)') '# MESA SDK: x86_64-linux-26.6.1'
      WRITE(U, '(A)') '# Compiler: GNU Fortran (GCC) 15.2.0'
      WRITE(U, '(A)') '# Flags: -O2 -ffixed-line-length-132 -w -fno-automatic'
      WRITE(U, '(A)') '# Units: 19 called files (f01brtt.f excluded)'
      WRITE(U, '(A)') '# UB note: M28Y12_NUM_SING runs with abort(2)=.TRUE. only (#2159).'

      CALL RUN_F01BR_DIRECT(U)
      CALL RUN_M28Y12_REDUCIBLE(U)
      CALL RUN_M28Y12_IRREDUCIBLE(U)
      CALL RUN_M28Y12_DUP_ERR(U)
      CALL RUN_M28Y12_SINGULAR(U)
      CALL RUN_M28BYS_SUITE(U)
      CALL RUN_M28CYN_OVERFLOW(U)
      CALL RUN_NAG_AND_UTILS(U)

      CLOSE(U)
      END

      SUBROUTINE WRITE_DVEC(U, KEY, V, N)
      IMPLICIT NONE
      INTEGER U, N, I
      CHARACTER*(*) KEY
      DOUBLE PRECISION V(N)
      WRITE(U, '(A,"=")', ADVANCE='NO') KEY
      DO I = 1, N
         IF (I .GT. 1) WRITE(U, '(",")', ADVANCE='NO')
         WRITE(U, '("0x",Z16.16)', ADVANCE='NO') V(I)
      END DO
      WRITE(U, *)
      END

      SUBROUTINE WRITE_IVEC(U, KEY, V, N)
      IMPLICIT NONE
      INTEGER U, N, I
      CHARACTER*(*) KEY
      INTEGER V(N)
      WRITE(U, '(A,"=")', ADVANCE='NO') KEY
      DO I = 1, N
         IF (I .GT. 1) WRITE(U, '(",")', ADVANCE='NO')
         WRITE(U, '(I0)', ADVANCE='NO') V(I)
      END DO
      WRITE(U, *)
      END

      SUBROUTINE WRITE_INT(U, KEY, VAL)
      IMPLICIT NONE
      INTEGER U, VAL
      CHARACTER*(*) KEY
      WRITE(U, '(A,"=",I0)') KEY, VAL
      END

      SUBROUTINE RUN_F01BR_DIRECT(U)
      IMPLICIT NONE
      INTEGER U, N, NZ, LICN, I
      PARAMETER (N=5, NZ=10, LICN=20)
      DOUBLE PRECISION A(LICN), W(N), AS(10)
      INTEGER ICN(LICN), IRN(NZ), JPTR(N), LENR(N), LENRL(N)
      INTEGER IP(N), IQ(N), IW5(N,5), IW2(N,2), IW3(N,3), IOR(N), IB(N)
      INTEGER IPTR(N), ICNS(10), IACTIV, IUP, NUM, NUMNZ, IFAIL
      INTEGER IDISP(10), LENOFF(N)

      DATA IRN /3,1,5,2,1,4,3,5,2,4/
      ICN(1:NZ) = (/2,4,5,2,1,3,3,4,1,4/)
      A(1:NZ) = (/2.5D0,-1.25D0,7.0D0,3.0D0,4.5D0,-0.5D0,6.25D0,1.5D0,0.75D0,8.0D0/)
      CALL F01BRZ(N, NZ, A, ICN, JPTR, IRN)
      CALL WRITE_DVEC(U, 'F01BRZ.a', A, NZ)
      CALL WRITE_IVEC(U, 'F01BRZ.icn', ICN, NZ)
      CALL WRITE_IVEC(U, 'F01BRZ.jptr', JPTR, N)
      CALL WRITE_IVEC(U, 'F01BRZ.irn', IRN, NZ)

      LENR = (/2,2,2,2,2/)
      IP = (/1,3,5,7,9/)
      ICN(1:NZ) = (/2,3,1,4,2,5,3,4,1,5/)
      CALL F01BRX(N, ICN, LICN, IP, LENR, IQ, NUMNZ, IW5)
      CALL WRITE_INT(U, 'F01BRX.numnz', NUMNZ)
      CALL WRITE_IVEC(U, 'F01BRX.iperm', IQ, N)

      LENR = (/2,2,1,2,2/)
      IP = (/1,3,5,6,8/)
      ICN(1:9) = (/1,2,1,2,3,1,4,4,5/)
      CALL F01BRV(N, ICN, LICN, IP, LENR, IOR, IB, NUM, IW3)
      CALL WRITE_INT(U, 'F01BRV.num', NUM)
      CALL WRITE_IVEC(U, 'F01BRV.ior', IOR, N)
      CALL WRITE_IVEC(U, 'F01BRV.ib', IB, N)

      A = 0.0D0
      ICN = 0
      A(1:9) = (/4.0D0,1.0D0,2.0D0,5.0D0,3.0D0,-1.0D0,6.0D0,2.0D0,7.0D0/)
      ICN(1:9) = (/1,2,1,2,3,1,4,4,5/)
      LENR = (/2,2,1,2,2/)
      IDISP = 0
      IFAIL = 1
      CALL F01BRY(N, ICN, A, LICN, LENR, IDISP, IP, IQ, LENOFF, IW5, IW2, .TRUE., IFAIL)
      CALL WRITE_INT(U, 'F01BRY.ifail', IFAIL)
      CALL WRITE_IVEC(U, 'F01BRY.idisp', IDISP, 10)
      CALL WRITE_IVEC(U, 'F01BRY.lenr', LENR, N)
      CALL WRITE_IVEC(U, 'F01BRY.lenoff', LENOFF, N)
      CALL WRITE_IVEC(U, 'F01BRY.ip', IP, N)
      CALL WRITE_IVEC(U, 'F01BRY.iq', IQ, N)
      CALL WRITE_DVEC(U, 'F01BRY.a', A, LICN)
      CALL WRITE_IVEC(U, 'F01BRY.icn', ICN, LICN)

      A = 0.0D0
      ICN = 0
      A(1:9) = (/4.0D0,1.0D0,2.0D0,5.0D0,3.0D0,-1.0D0,6.0D0,2.0D0,7.0D0/)
      ICN(1:9) = (/1,2,1,2,3,1,4,4,5/)
      LENR = (/2,2,1,2,2/)
      IDISP = 0
      IFAIL = 11
      CALL F01BRY(N, ICN, A, 9, LENR, IDISP, IP, IQ, LENOFF, IW5, IW2, .TRUE., IFAIL)
      CALL WRITE_INT(U, 'F01BRY_TIGHT.ifail', IFAIL)
      CALL WRITE_IVEC(U, 'F01BRY_TIGHT.idisp', IDISP, 10)

      LENR(1:4) = (/2,1,2,1/)
      ICN(1:6) = (/1,4,2,1,3,4/)
      A(1:6) = (/1.0D0,2.0D0,3.0D0,4.0D0,5.0D0,6.0D0/)
      IP(1:4) = (/3,1,4,2/)
      IQ(1:4) = (/4,2,1,3/)
      CALL F01BRR(4, ICN, A, 6, LENR, IP, IQ, IW2, IRN)
      CALL WRITE_IVEC(U, 'F01BRR.lenr', LENR, 4)
      CALL WRITE_IVEC(U, 'F01BRR.icn', ICN, 6)
      CALL WRITE_DVEC(U, 'F01BRR.a', A, 6)

      DO I = 1, 10
         AS(I) = DBLE(I) * 1.5D0
      END DO
      ICNS = (/0,0,1,2,0,3,0,4,5,0/)
      IPTR(1:2) = (/3,8/)
      IACTIV = 3
      IUP = 0
      CALL F01BRS(AS, ICNS, IPTR, 2, IACTIV, 10, .TRUE., IUP)
      CALL WRITE_INT(U, 'F01BRS_REAL.iactiv', IACTIV)
      CALL WRITE_INT(U, 'F01BRS_REAL.iup', IUP)
      CALL WRITE_IVEC(U, 'F01BRS_REAL.iptr', IPTR, 2)
      CALL WRITE_IVEC(U, 'F01BRS_REAL.icn', ICNS, 10)
      CALL WRITE_DVEC(U, 'F01BRS_REAL.a', AS, 10)

      AS = -99.0D0
      ICNS = (/0,1,0,2,3,0,4,0,0,5/)
      IPTR(1:2) = (/2,7/)
      IACTIV = 2
      IUP = 4
      CALL F01BRS(AS, ICNS, IPTR, 2, IACTIV, 10, .FALSE., IUP)
      CALL WRITE_INT(U, 'F01BRS_INT.iactiv', IACTIV)
      CALL WRITE_INT(U, 'F01BRS_INT.iup', IUP)
      CALL WRITE_IVEC(U, 'F01BRS_INT.iptr', IPTR, 2)
      CALL WRITE_IVEC(U, 'F01BRS_INT.icn', ICNS, 10)

      LENR(1:3) = (/2,3,2/)
      LENRL(1:3) = (/0,1,1/)
      ICN(1:7) = (/1,3,1,2,3,2,3/)
      A(1:7) = (/2.0D0,-0.5D0,0.25D0,4.0D0,1.5D0,-0.75D0,3.0D0/)
      CALL F01BRQ(3, ICN, A, 7, LENR, LENRL, W)
      CALL WRITE_DVEC(U, 'F01BRQ.w', W, 3)

      LENR(1:3) = (/1,1,0/)
      IP(1:3) = (/1,2,3/)
      ICN(1:2) = (/2,2/)
      CALL F01BRX(3, ICN, 10, IP, LENR, IQ, NUMNZ, IW5)
      CALL WRITE_INT(U, 'F01BRW_SING.numnz', NUMNZ)
      CALL WRITE_IVEC(U, 'F01BRW_SING.iperm', IQ, 3)
      END

      SUBROUTINE RUN_M28Y12_REDUCIBLE(U)
      IMPLICIT NONE
      INTEGER U, N, NZ, LICN, LIRN
      PARAMETER (N=6, NZ=15, LICN=48, LIRN=48)
      DOUBLE PRECISION A(LICN), W(N), RHS(N), RHS0(N), RESID, A0(NZ)
      INTEGER IRN(LIRN), ICN(LICN), IKEEP(N,5), IW(N,8), IDISP(11), IFAIL
      INTEGER IRN0(NZ), ICN0(NZ)
      LOGICAL ABORT(4)

      IRN0 = (/6,4,2,5,1,3,6,5,4,3,2,1,5,4,6/)
      ICN0 = (/5,3,1,5,2,4,6,6,4,3,2,1,2,1,3/)
      A0 = (/0.5D0,-0.3D0,1.25D0,5.0D0,-0.75D0,0.4D0,6.0D0,1.5D0,4.5D0,3.5D0,4.0D0,2.5D0,0.2D0,-0.6D0,0.8D0/)
      RHS0 = (/1.0D0,-2.0D0,3.5D0,0.5D0,-1.25D0,2.75D0/)
      ABORT = (/.FALSE.,.FALSE.,.FALSE.,.FALSE./)

      A = 0.0D0
      ICN = 0
      IRN = 0
      A(1:NZ) = A0
      ICN(1:NZ) = ICN0
      IRN(1:NZ) = IRN0
      IDISP = (/0,0,0,0,0,0,0,91,92,93,94/)
      IFAIL = 1
      CALL M28Y12(N, NZ, A, LICN, IRN, LIRN, ICN, 0.1D0, IKEEP, IW, W, .TRUE., .TRUE., ABORT, IDISP, IFAIL, 0.0D0)
      CALL WRITE_INT(U, 'M28Y12_RED_BLK.ifail', IFAIL)
      CALL WRITE_IVEC(U, 'M28Y12_RED_BLK.idisp', IDISP, 11)
      CALL WRITE_IVEC(U, 'M28Y12_RED_BLK.ikeep', IKEEP, 5*N)
      CALL WRITE_DVEC(U, 'M28Y12_RED_BLK.w', W, N)
      CALL WRITE_DVEC(U, 'M28Y12_RED_BLK.a_head', A, 15)
      CALL WRITE_IVEC(U, 'M28Y12_RED_BLK.icn_head', ICN, 15)

      RHS = RHS0
      CALL M28CYS(N, A, LICN, ICN, IKEEP, RHS, W, 1, IDISP(1:2), RESID)
      CALL WRITE_DVEC(U, 'M28Y12_RED_BLK.cys_fwd_x', RHS, N)
      CALL WRITE_DVEC(U, 'M28Y12_RED_BLK.cys_fwd_r', (/RESID/), 1)

      RHS = RHS0
      CALL M28CYS(N, A, LICN, ICN, IKEEP, RHS, W, 2, IDISP(1:2), RESID)
      CALL WRITE_DVEC(U, 'M28Y12_RED_BLK.cys_tr_x', RHS, N)
      CALL WRITE_DVEC(U, 'M28Y12_RED_BLK.cys_tr_r', (/RESID/), 1)

      RHS = RHS0
      IFAIL = 9
      CALL M28CYN(N, A, LICN, ICN, IKEEP, RHS, W, IW, 1, IDISP(1:2), RESID, IFAIL)
      CALL WRITE_INT(U, 'M28Y12_RED_BLK.cyn_fwd_ifail', IFAIL)
      CALL WRITE_DVEC(U, 'M28Y12_RED_BLK.cyn_fwd_x', RHS, N)
      CALL WRITE_DVEC(U, 'M28Y12_RED_BLK.cyn_fwd_r', (/RESID/), 1)

      RHS = RHS0
      IFAIL = 9
      CALL M28CYN(N, A, LICN, ICN, IKEEP, RHS, W, IW, 2, IDISP(1:2), RESID, IFAIL)
      CALL WRITE_INT(U, 'M28Y12_RED_BLK.cyn_tr_ifail', IFAIL)
      CALL WRITE_DVEC(U, 'M28Y12_RED_BLK.cyn_tr_x', RHS, N)
      CALL WRITE_DVEC(U, 'M28Y12_RED_BLK.cyn_tr_r', (/RESID/), 1)

      A = 0.0D0
      ICN = 0
      IRN = 0
      A(1:NZ) = A0
      ICN(1:NZ) = ICN0
      IRN(1:NZ) = IRN0
      IDISP = (/0,0,0,0,0,0,0,91,92,93,94/)
      IFAIL = 1
      CALL M28Y12(N, NZ, A, LICN, IRN, LIRN, ICN, 0.5D0, IKEEP, IW, W, .FALSE., .TRUE., ABORT, IDISP, IFAIL, 0.0D0)
      CALL WRITE_INT(U, 'M28Y12_RED_NOBLK.ifail', IFAIL)
      CALL WRITE_IVEC(U, 'M28Y12_RED_NOBLK.idisp', IDISP, 11)
      CALL WRITE_DVEC(U, 'M28Y12_RED_NOBLK.w', W, N)
      RHS = RHS0
      CALL M28CYS(N, A, LICN, ICN, IKEEP, RHS, W, 1, IDISP(1:2), RESID)
      CALL WRITE_DVEC(U, 'M28Y12_RED_NOBLK.cys_fwd_x', RHS, N)
      END

      SUBROUTINE RUN_M28Y12_IRREDUCIBLE(U)
      IMPLICIT NONE
      INTEGER U, N, NZ, K, I
      PARAMETER (N=10, NZ=34)
      INTEGER IRN0(NZ), ICN0(NZ)
      DOUBLE PRECISION A0(NZ)

      K = 0
      DO I = 1, N
         K = K + 1
         IRN0(K) = I
         ICN0(K) = I
         A0(K) = 5.0D0 + 0.125D0 * DBLE(I)
         IF (I .LT. N) THEN
            K = K + 1
            IRN0(K) = I
            ICN0(K) = I + 1
            A0(K) = -0.5D0 - 0.05D0 * DBLE(I)
            K = K + 1
            IRN0(K) = I + 1
            ICN0(K) = I
            A0(K) = 0.75D0 + 0.025D0 * DBLE(I)
         END IF
      END DO
      K = K + 1; IRN0(K) = 1; ICN0(K) = 6; A0(K) = 0.9D0
      K = K + 1; IRN0(K) = 2; ICN0(K) = 9; A0(K) = -0.8D0
      K = K + 1; IRN0(K) = 4; ICN0(K) = 10; A0(K) = 0.6D0
      K = K + 1; IRN0(K) = 7; ICN0(K) = 1; A0(K) = -0.7D0
      K = K + 1; IRN0(K) = 10; ICN0(K) = 3; A0(K) = 0.5D0
      K = K + 1; IRN0(K) = 8; ICN0(K) = 2; A0(K) = -0.4D0

      CALL RUN_IRR_GC_OK(U, N, NZ, IRN0, ICN0, A0)
      CALL RUN_IRR_GC_FAIL5(U, N, NZ, IRN0, ICN0, A0)
      CALL RUN_IRR_THR(U, N, NZ, IRN0, ICN0, A0)
      END

      SUBROUTINE RUN_IRR_GC_OK(U, N, NZ, IRN0, ICN0, A0)
      IMPLICIT NONE
      INTEGER U, N, NZ, LICN, LIRN, I
      PARAMETER (LICN=65, LIRN=36)
      INTEGER IRN0(NZ), ICN0(NZ), IRN(LIRN), ICN(LICN), IKEEP(N,5), IW(N,8), IDISP(11), IFAIL
      DOUBLE PRECISION A0(NZ), A(LICN), W(N), RHS(N), RESID
      LOGICAL ABORT(4)

      ABORT = .FALSE.
      A = 0.0D0
      ICN = 0
      IRN = 0
      A(1:NZ) = A0
      ICN(1:NZ) = ICN0
      IRN(1:NZ) = IRN0
      IDISP = 0
      IFAIL = 1
      CALL M28Y12(N, NZ, A, LICN, IRN, LIRN, ICN, 0.1D0, IKEEP, IW, W, .TRUE., .TRUE., ABORT, IDISP, IFAIL, 0.0D0)
      CALL WRITE_INT(U, 'M28Y12_IRR_GC_OK.ifail', IFAIL)
      CALL WRITE_IVEC(U, 'M28Y12_IRR_GC_OK.idisp', IDISP, 11)
      CALL WRITE_DVEC(U, 'M28Y12_IRR_GC_OK.w', W, N)
      CALL WRITE_DVEC(U, 'M28Y12_IRR_GC_OK.a_head', A, 48)
      CALL WRITE_IVEC(U, 'M28Y12_IRR_GC_OK.icn_head', ICN, 48)
      DO I = 1, N
         RHS(I) = DBLE(I) * 0.5D0 - 2.0D0
      END DO
      CALL M28CYS(N, A, LICN, ICN, IKEEP, RHS, W, 1, IDISP(1:2), RESID)
      CALL WRITE_DVEC(U, 'M28Y12_IRR_GC_OK.cys_fwd_x', RHS, N)
      CALL WRITE_DVEC(U, 'M28Y12_IRR_GC_OK.cys_fwd_r', (/RESID/), 1)
      END

      SUBROUTINE RUN_IRR_GC_FAIL5(U, N, NZ, IRN0, ICN0, A0)
      IMPLICIT NONE
      INTEGER U, N, NZ, LICN, LIRN
      PARAMETER (LICN=55, LIRN=50)
      INTEGER IRN0(NZ), ICN0(NZ), IRN(LIRN), ICN(LICN), IKEEP(N,5), IW(N,8), IDISP(11), IFAIL
      DOUBLE PRECISION A0(NZ), A(LICN), W(N)
      LOGICAL ABORT(4)

      ABORT = .FALSE.
      A = 0.0D0
      ICN = 0
      IRN = 0
      A(1:NZ) = A0
      ICN(1:NZ) = ICN0
      IRN(1:NZ) = IRN0
      IDISP = 0
      IFAIL = 1
      CALL M28Y12(N, NZ, A, LICN, IRN, LIRN, ICN, 0.1D0, IKEEP, IW, W, .TRUE., .TRUE., ABORT, IDISP, IFAIL, 0.0D0)
      CALL WRITE_INT(U, 'M28Y12_IRR_GC_FAIL5.ifail', IFAIL)
      CALL WRITE_IVEC(U, 'M28Y12_IRR_GC_FAIL5.idisp', IDISP, 11)
      CALL WRITE_DVEC(U, 'M28Y12_IRR_GC_FAIL5.a_head', A, 15)
      END

      SUBROUTINE RUN_IRR_THR(U, N, NZ, IRN0, ICN0, A0)
      IMPLICIT NONE
      INTEGER U, N, NZ, LICN, LIRN, I
      PARAMETER (LICN=120, LIRN=120)
      INTEGER IRN0(NZ), ICN0(NZ), IRN(LIRN), ICN(LICN), IKEEP(N,5), IW(N,8), IDISP(11), IFAIL
      DOUBLE PRECISION A0(NZ), A(LICN), W(N), RHS(N), RESID
      LOGICAL ABORT(4)

      ABORT = .FALSE.
      A = 0.0D0
      ICN = 0
      IRN = 0
      A(1:NZ) = A0
      ICN(1:NZ) = ICN0
      IRN(1:NZ) = IRN0
      IDISP = 0
      IFAIL = 1
      CALL M28Y12(N, NZ, A, LICN, IRN, LIRN, ICN, 0.1D0, IKEEP, IW, W, .TRUE., .TRUE., ABORT, IDISP, IFAIL, 0.05D0)
      CALL WRITE_INT(U, 'M28Y12_IRR_THR.ifail', IFAIL)
      CALL WRITE_IVEC(U, 'M28Y12_IRR_THR.idisp', IDISP, 11)
      CALL WRITE_DVEC(U, 'M28Y12_IRR_THR.w', W, N)
      DO I = 1, N
         RHS(I) = DBLE(I) * 0.25D0 - 1.0D0
      END DO
      CALL M28CYS(N, A, LICN, ICN, IKEEP, RHS, W, 1, IDISP(1:2), RESID)
      CALL WRITE_DVEC(U, 'M28Y12_IRR_THR.fwd_x', RHS, N)
      END

      SUBROUTINE RUN_M28Y12_DUP_ERR(U)
      IMPLICIT NONE
      INTEGER U, N, NZ, LICN, LIRN
      PARAMETER (N=3, NZ=6, LICN=20, LIRN=20)
      DOUBLE PRECISION A(LICN), W(N)
      INTEGER IRN(LIRN), ICN(LICN), IKEEP(N,5), IW(N,8), IDISP(11), IFAIL
      LOGICAL ABORT(4)

      A = 0.0D0
      ICN = 0
      IRN = 0
      IRN(1:NZ) = (/1,1,2,2,3,3/)
      ICN(1:NZ) = (/1,1,2,3,2,3/)
      A(1:NZ) = (/2.0D0,3.0D0,4.0D0,1.0D0,-0.5D0,5.0D0/)
      ABORT = .FALSE.
      IDISP = 0
      IFAIL = 1
      CALL M28Y12(N, NZ, A, LICN, IRN, LIRN, ICN, 0.1D0, IKEEP, IW, W, .TRUE., .TRUE., ABORT, IDISP, IFAIL, 0.0D0)
      CALL WRITE_INT(U, 'M28Y12_DUP_OK.ifail', IFAIL)
      CALL WRITE_IVEC(U, 'M28Y12_DUP_OK.idisp', IDISP, 11)
      CALL WRITE_DVEC(U, 'M28Y12_DUP_OK.w', W, N)
      CALL WRITE_DVEC(U, 'M28Y12_DUP_OK.a_head', A, 5)

      IRN(1:NZ) = (/1,1,2,2,3,3/)
      ICN(1:NZ) = (/1,1,2,3,2,3/)
      A(1:NZ) = (/2.0D0,3.0D0,4.0D0,1.0D0,-0.5D0,5.0D0/)
      ABORT(4) = .TRUE.
      IFAIL = 11
      CALL M28Y12(N, NZ, A, LICN, IRN, LIRN, ICN, 0.1D0, IKEEP, IW, W, .TRUE., .TRUE., ABORT, IDISP, IFAIL, 0.0D0)
      CALL WRITE_INT(U, 'M28Y12_DUP_ABORT.ifail', IFAIL)

      ABORT = .FALSE.
      IFAIL = 1
      CALL M28Y12(0, NZ, A, LICN, IRN, LIRN, ICN, 0.1D0, IKEEP, IW, W, .TRUE., .FALSE., ABORT, IDISP, IFAIL, 0.0D0)
      CALL WRITE_INT(U, 'M28Y12_ERR.n', IFAIL)
      IFAIL = 1
      CALL M28Y12(N, 0, A, LICN, IRN, LIRN, ICN, 0.1D0, IKEEP, IW, W, .TRUE., .FALSE., ABORT, IDISP, IFAIL, 0.0D0)
      CALL WRITE_INT(U, 'M28Y12_ERR.nz', IFAIL)
      IFAIL = 1
      CALL M28Y12(N, NZ, A, 2, IRN, LIRN, ICN, 0.1D0, IKEEP, IW, W, .TRUE., .FALSE., ABORT, IDISP, IFAIL, 0.0D0)
      CALL WRITE_INT(U, 'M28Y12_ERR.licn', IFAIL)
      IFAIL = 1
      CALL M28Y12(N, NZ, A, LICN, IRN, 2, ICN, 0.1D0, IKEEP, IW, W, .TRUE., .FALSE., ABORT, IDISP, IFAIL, 0.0D0)
      CALL WRITE_INT(U, 'M28Y12_ERR.lirn', IFAIL)
      IRN(1:2) = (/1,9/)
      ICN(1:2) = (/1,1/)
      IFAIL = 1
      CALL M28Y12(N, 2, A, LICN, IRN, LIRN, ICN, 0.1D0, IKEEP, IW, W, .TRUE., .FALSE., ABORT, IDISP, IFAIL, 0.0D0)
      CALL WRITE_INT(U, 'M28Y12_ERR.oob', IFAIL)
      END

      SUBROUTINE RUN_M28Y12_SINGULAR(U)
      IMPLICIT NONE
      INTEGER U, N, LICN, LIRN
      PARAMETER (N=3, LICN=20, LIRN=20)
      DOUBLE PRECISION A(LICN), W(N), RHS(N), RESID
      INTEGER IRN(LIRN), ICN(LICN), IKEEP(N,5), IW(N,8), IDISP(11), IFAIL
      LOGICAL ABORT(4)

      A = 0.0D0
      ICN = 0
      IRN = 0
      IRN(1:3) = (/1,1,2/)
      ICN(1:3) = (/1,2,2/)
      A(1:3) = (/2.0D0,1.0D0,3.0D0/)
      ABORT = .FALSE.
      IDISP = 0
      IFAIL = 1
      CALL M28Y12(N, 3, A, LICN, IRN, LIRN, ICN, 0.1D0, IKEEP, IW, W, .TRUE., .TRUE., ABORT, IDISP, IFAIL, 0.0D0)
      CALL WRITE_INT(U, 'M28Y12_STRUCT_SING.ifail', IFAIL)
      CALL WRITE_IVEC(U, 'M28Y12_STRUCT_SING.idisp', IDISP, 11)
      RHS = (/1.0D0,2.0D0,5.0D0/)
      CALL M28CYS(N, A, LICN, ICN, IKEEP, RHS, W, 1, IDISP(1:2), RESID)
      CALL WRITE_DVEC(U, 'M28Y12_STRUCT_SING.fwd_x', RHS, N)
      CALL WRITE_DVEC(U, 'M28Y12_STRUCT_SING.fwd_r', (/RESID/), 1)
      RHS = (/1.0D0,2.0D0,5.0D0/)
      CALL M28CYS(N, A, LICN, ICN, IKEEP, RHS, W, 2, IDISP(1:2), RESID)
      CALL WRITE_DVEC(U, 'M28Y12_STRUCT_SING.tr_x', RHS, N)
      CALL WRITE_DVEC(U, 'M28Y12_STRUCT_SING.tr_r', (/RESID/), 1)

      A(1:3) = (/2.0D0,1.0D0,3.0D0/)
      IRN(1:3) = (/1,1,2/)
      ICN(1:3) = (/1,2,2/)
      ABORT(1) = .TRUE.
      IFAIL = 1
      CALL M28Y12(N, 3, A, LICN, IRN, LIRN, ICN, 0.1D0, IKEEP, IW, W, .TRUE., .FALSE., ABORT, IDISP, IFAIL, 0.0D0)
      CALL WRITE_INT(U, 'M28Y12_STRUCT_ABORT.ifail', IFAIL)

C     Numerically singular 2x2 with abort(2)=.TRUE. exits before m28aux.f:580.
      A = 0.0D0
      ICN = 0
      IRN = 0
      IRN(1:4) = (/1,1,2,2/)
      ICN(1:4) = (/1,2,1,2/)
      A(1:4) = (/2.0D0,4.0D0,1.0D0,2.0D0/)
      ABORT = (/.FALSE.,.TRUE.,.FALSE.,.FALSE./)
      IDISP = 0
      IFAIL = 1
      CALL M28Y12(2, 4, A, LICN, IRN, LIRN, ICN, 0.1D0, IKEEP, IW, W, .TRUE., .FALSE., ABORT, IDISP, IFAIL, 0.0D0)
      CALL WRITE_INT(U, 'M28Y12_NUM_SING_ABORT.ifail', IFAIL)
      END

      SUBROUTINE RUN_M28BYS_SUITE(U)
      IMPLICIT NONE
      INTEGER U, N, NZ, LICN, LIRN
      PARAMETER (N=6, NZ=15, LICN=48, LIRN=48)
      DOUBLE PRECISION A(LICN), W(N), RMIN, RHS(N), RESID, ANEW(NZ)
      INTEGER IRN(LIRN), ICN(LICN), IKEEP(N,5), IW(N,8), IDISP(11), IFAIL
      INTEGER IV(NZ), JV(NZ)
      LOGICAL ABORT4(4)
      DOUBLE PRECISION AB(10), WB(4)
      INTEGER ICNB(10), LENRB(4), LENRLB(4), IPB(4), IQB(4), IWB(4,2), IDB(2), IFB

      IV = (/6,4,2,5,1,3,6,5,4,3,2,1,5,4,6/)
      JV = (/5,3,1,5,2,4,6,6,4,3,2,1,2,1,3/)
      ANEW = (/0.75D0,-0.25D0,1.5D0,6.0D0,-0.5D0,0.25D0,7.0D0,1.25D0,5.5D0,4.5D0,5.0D0,3.5D0,0.1D0,-0.4D0,0.9D0/)
      ABORT4 = .FALSE.

      A = 0.0D0
      ICN = 0
      IRN = 0
      A(1:NZ) = ANEW
      ICN(1:NZ) = JV
      IRN(1:NZ) = IV
      IDISP = 0
      IFAIL = 1
      CALL M28Y12(N, NZ, A, LICN, IRN, LIRN, ICN, 0.1D0, IKEEP, IW, W, .TRUE., .TRUE., ABORT4, IDISP, IFAIL, 0.0D0)

      A(1:NZ) = ANEW * 1.25D0 + 0.125D0
      IFAIL = 1
      CALL M28BYS(N, NZ, A, LICN, IV, JV, ICN, IKEEP, IW, W, .TRUE., 1.0D-2, RMIN, .FALSE., IDISP(1:2), IFAIL)
      CALL WRITE_INT(U, 'M28BYS_OK.ifail', IFAIL)
      CALL WRITE_DVEC(U, 'M28BYS_OK.rmin', (/RMIN/), 1)
      CALL WRITE_DVEC(U, 'M28BYS_OK.w', W, N)
      CALL WRITE_DVEC(U, 'M28BYS_OK.a_head', A, 15)
      RHS = (/1.0D0,-1.0D0,2.0D0,-2.0D0,3.0D0,-3.0D0/)
      CALL M28CYS(N, A, LICN, ICN, IKEEP, RHS, W, 1, IDISP(1:2), RESID)
      CALL WRITE_DVEC(U, 'M28BYS_OK.cys_fwd_x', RHS, N)

      A(1:NZ) = ANEW
      A(11) = 1.0D-3
      IFAIL = 11
      CALL M28BYS(N, NZ, A, LICN, IV, JV, ICN, IKEEP, IW, W, .TRUE., 0.5D0, RMIN, .FALSE., IDISP(1:2), IFAIL)
      CALL WRITE_INT(U, 'M28BYS_SUB.noisy_ifail', IFAIL)
      CALL WRITE_DVEC(U, 'M28BYS_SUB.rmin', (/RMIN/), 1)

      A(1:NZ) = ANEW
      A(11) = 1.0D-3
      IFAIL = 1
      CALL M28BYS(N, NZ, A, LICN, IV, JV, ICN, IKEEP, IW, W, .TRUE., 0.5D0, RMIN, .FALSE., IDISP(1:2), IFAIL)
      CALL WRITE_INT(U, 'M28BYS_SUB.silent_ifail', IFAIL)

      A(1:NZ) = ANEW
      A(12) = 0.0D0
      A(3) = 0.0D0
      A(5) = 0.0D0
      IW(1,1) = -999
      IFAIL = 11
      CALL M28BYS(N, NZ, A, LICN, IV, JV, ICN, IKEEP, IW, W, .TRUE., 0.0D0, RMIN, .FALSE., IDISP(1:2), IFAIL)
      CALL WRITE_INT(U, 'M28BYS_ZERO.ifail', IFAIL)
      CALL WRITE_INT(U, 'M28BYS_ZERO.iw11', IW(1,1))

      A(1:NZ) = ANEW
      IV(1) = 1
      JV(1) = 6
      IFAIL = 1
      CALL M28BYS(N, NZ, A, LICN, IV, JV, ICN, IKEEP, IW, W, .FALSE., 0.0D0, RMIN, .FALSE., IDISP(1:2), IFAIL)
      CALL WRITE_INT(U, 'M28BYS_ERR.offpat', IFAIL)

      IV(1) = 99
      IFAIL = 1
      CALL M28BYS(N, NZ, A, LICN, IV, JV, ICN, IKEEP, IW, W, .FALSE., 0.0D0, RMIN, .FALSE., IDISP(1:2), IFAIL)
      CALL WRITE_INT(U, 'M28BYS_ERR.oob', IFAIL)

      IV(1) = 6; JV(1) = 5
      IV(2) = 6; JV(2) = 5
      IFAIL = 1
      CALL M28BYS(N, NZ, A, LICN, IV, JV, ICN, IKEEP, IW, W, .FALSE., 0.0D0, RMIN, .TRUE., IDISP(1:2), IFAIL)
      CALL WRITE_INT(U, 'M28BYS_ERR.dup', IFAIL)

      IFAIL = 1
      CALL M28BYS(0, NZ, A, LICN, IV, JV, ICN, IKEEP, IW, W, .FALSE., 0.0D0, RMIN, .FALSE., IDISP(1:2), IFAIL)
      CALL WRITE_INT(U, 'M28BYS_ERR.n', IFAIL)
      IFAIL = 1
      CALL M28BYS(N, 0, A, LICN, IV, JV, ICN, IKEEP, IW, W, .FALSE., 0.0D0, RMIN, .FALSE., IDISP(1:2), IFAIL)
      CALL WRITE_INT(U, 'M28BYS_ERR.nz', IFAIL)
      IFAIL = 1
      CALL M28BYS(N, NZ, A, 2, IV, JV, ICN, IKEEP, IW, W, .FALSE., 0.0D0, RMIN, .FALSE., IDISP(1:2), IFAIL)
      CALL WRITE_INT(U, 'M28BYS_ERR.licn', IFAIL)

      LENRB = (/3,3,2,1/)
      LENRLB = (/0,1,1,0/)
      ICNB(1:9) = (/1,3,4,1,2,4,1,3,4/)
      AB(1:9) = (/2.0D0,1.0D0,3.0D0,4.0D0,5.0D0,7.0D0,2.0D0,6.0D0,7.0D0/)
      IPB = (/1,2,3,4/)
      IQB = (/1,2,3,4/)
      IDB = (/1,9/)
      WB = 0.0D0
      IWB = 0
      CALL M30BYS(4, ICNB, AB, 10, LENRB, LENRLB, IDB, IPB, IQB, WB, IWB, 0.0D0, RMIN, IFB)
      CALL WRITE_INT(U, 'M30BYS_DIRECT.ifail', IFB)
      CALL WRITE_DVEC(U, 'M30BYS_DIRECT.a', AB, 9)
      CALL WRITE_DVEC(U, 'M30BYS_DIRECT.w', WB, 4)
      END

      SUBROUTINE RUN_M28CYN_OVERFLOW(U)
      IMPLICIT NONE
      INTEGER U, N, LICN
      PARAMETER (N=2, LICN=4)
      DOUBLE PRECISION A(LICN), RHS(N), W(N), RESID
      INTEGER ICN(LICN), IKEEP(N,5), IW(N,2), IDISP(2), IFAIL

      A = (/1.0D10,1.0D0,1.0D0,0.0D0/)
      ICN = (/1,1,2,0/)
      IKEEP(:,1) = (/1,1/)
      IKEEP(:,2) = (/1,2/)
      IKEEP(:,3) = (/1,2/)
      IKEEP(:,4) = (/0,0/)
      IKEEP(:,5) = (/0,1/)
      IDISP = (/2,3/)
      RHS = (/1.0D295,1.0D0/)
      IFAIL = 0
      CALL M28CYN(N, A, LICN, ICN, IKEEP, RHS, W, IW, 1, IDISP, RESID, IFAIL)
      CALL WRITE_INT(U, 'M28CYN_OVF_OFF.ifail', IFAIL)
      CALL WRITE_INT(U, 'M28CYN_OVF_OFF.ip2', IKEEP(2,2))

      A = (/1.0D0,1.0D10,1.0D0,0.0D0/)
      ICN = (/1,1,2,0/)
      IKEEP(:,1) = (/1,2/)
      IKEEP(:,2) = (/1,2/)
      IKEEP(:,3) = (/1,2/)
      IKEEP(:,4) = (/0,1/)
      IKEEP(:,5) = (/-1,0/)
      IDISP = (/1,3/)
      RHS = (/1.0D295,1.0D0/)
      IFAIL = 0
      CALL M28CYN(N, A, LICN, ICN, IKEEP, RHS, W, IW, 1, IDISP, RESID, IFAIL)
      CALL WRITE_INT(U, 'M28CYN_OVF_L.ifail', IFAIL)
      CALL WRITE_INT(U, 'M28CYN_OVF_L.ip2', IKEEP(2,2))

      A = (/1.0D-100,1.0D0,0.0D0,0.0D0/)
      ICN = (/1,2,0,0/)
      IKEEP(:,1) = (/1,1/)
      IKEEP(:,2) = (/1,2/)
      IKEEP(:,3) = (/1,2/)
      IKEEP(:,4) = (/0,0/)
      IKEEP(:,5) = (/-1,0/)
      IDISP = (/1,2/)
      RHS = (/1.0D40,1.0D0/)
      IFAIL = 0
      CALL M28CYN(N, A, LICN, ICN, IKEEP, RHS, W, IW, 1, IDISP, RESID, IFAIL)
      CALL WRITE_INT(U, 'M28CYN_OVF_U.ifail', IFAIL)
      CALL WRITE_INT(U, 'M28CYN_OVF_U.ip2', IKEEP(2,2))

      IKEEP(:,2) = (/1,2/)
      RHS = (/1.0D40,1.0D0/)
      IFAIL = 9
      CALL M28CYN(N, A, LICN, ICN, IKEEP, RHS, W, IW, 2, IDISP, RESID, IFAIL)
      CALL WRITE_INT(U, 'M28CYN_TR_NO_OVF.ifail', IFAIL)
      CALL WRITE_DVEC(U, 'M28CYN_TR_NO_OVF.x', RHS, 2)
      END

      SUBROUTINE RUN_NAG_AND_UTILS(U)
      IMPLICIT NONE
      INTEGER U, NERR, NADV, LWORDM(10), NWORDM, I, LTIME, IRET
      INTEGER P01ABF
      EXTERNAL P01ABF
      CHARACTER*132 WORDM(10)
      CHARACTER*200 S
      CHARACTER*1 REC(1)
      REAL RT

      CALL X04AAF(0, NERR)
      CALL X04ABF(0, NADV)
      CALL WRITE_IVEC(U, 'X04.defaults', (/NERR,NADV/), 2)
      NERR = 9
      CALL X04AAF(1, NERR)
      NERR = 0
      CALL X04AAF(0, NERR)
      NADV = 12
      CALL X04ABF(1, NADV)
      NADV = 0
      CALL X04ABF(0, NADV)
      CALL WRITE_IVEC(U, 'X04.set', (/NERR,NADV/), 2)

      IRET = P01ABF(1, 5, 'M28Y12', 0, REC)
      CALL WRITE_INT(U, 'P01ABF.soft', IRET)
      IRET = P01ABF(1, 0, 'M28Y12', 0, REC)
      CALL WRITE_INT(U, 'P01ABF.zero', IRET)

      S = '   alpha  beta'//CHAR(9)//'gamma   delta   '
      WORDM = ' '
      CALL WORDS(S, WORDM, LWORDM, NWORDM)
      CALL WRITE_INT(U, 'WORDS.count', NWORDM)
      DO I = 1, NWORDM
         WRITE(U, '("WORDS.w",I0,"=",I0,":",A)') I, LWORDM(I), WORDM(I)(1:LWORDM(I))
      END DO

      S = REPEAT('a', 135)//' end'
      WORDM = ' '
      CALL WORDS(S, WORDM, LWORDM, NWORDM)
      CALL WRITE_IVEC(U, 'WORDS.long', (/NWORDM,LWORDM(1),LWORDM(2),LWORDM(3)/), 4)

      CALL BURNC()
      CALL WRITE_INT(U, 'LTIME.val', LTIME(42))
      CALL TREMAIN(RT, 12.5)
      WRITE(U, '("TREMAIN.f32=0x",Z8.8)') RT
      END
