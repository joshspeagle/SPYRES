! SPDX-License-Identifier: GPL-3.0-or-later
! Standalone oracle driver for STELLA S1c-2 (13 modules + URSOS; #172).
! Built with MESA SDK gfortran using -ffixed-line-length-132 -w -fno-automatic,
! matching stella/obj/f90StellaGF.mak:176-185.

      Program StellaS1c2Oracle
      Implicit Real*8 (A-H, O-Z)
      Integer*8 bits, zbits
      External zbits
      PARAMETER(NVARS=3)
      include 'nfreq_and_mzone.inc'
      PARAMETER(NYDIM=(NVARS+2*NFREQ)*Mzon,MAXDER=4)
      PARAMETER(NZ=3000000,LICN=4*NZ,LIRN=2*NZ)
      Parameter(Nstage=28,Natom=15,Mfreq=130,KOMAX=80,Lcurdm=1000)
      Parameter(NP=15+15-1,NPTSMAX=25,Nfrgam=1)
      Integer Zn(Natom),ZnCo(Natom+1)
      Dimension AZ(Natom)
      Common/AZZn/AZ,Zn,ZnCo
      Common/NiAdap/tday,t_eve,XNifor(Mzon),AMeveNi,KNadap
      LOGICAL FRST,NEEDBR,CONV,CHNCND,SCAT,SEP,LTHICK,EDTM
      LOGICAL EVALJA,OLDJAC,BADSTE,RadP,BEGRUN,Givdtl,freqfind
      Common/Kmzon/km,kmhap,Jac,FRST
      COMMON/STCOM1/t,H,HMIN,HMAX,EPS,N,METH,KFLAG,JSTART
      COMMON/YMAX/YMAX(NYDIM)
      COMMON/YSTIF/Y(NYDIM,MAXDER+1)
      COMMON/HNUSED/HUSED,NQUSED,NFUN,NJAC,NITER,NFAIL
      COMMON/HNT/HNT(7)
      COMMON/STJAC/THRMAT,HL,AJAC(LICN),IRN(LIRN),ICN(LICN),
     * WJAC(NYDIM),FSAVE(NYDIM*2),IKEEP(5*NYDIM),IW(8*NYDIM),
     * IDISP(11),NZMOD,NEEDBR
      COMMON/CUTOFF/FLOOR(NVARS+1),Wacc(NVARS+1),FitTau,TauTol,Rvis,
     * CONV,CHNCND,SCAT,SEP
      COMMON/THICK/LTHICK(Nfreq,Mzon)
      COMMON/CONVEC/UC(Mzon),YAINV(Mzon)
      COMMON/RAD/EDDJ(Mzon,Nfreq),EDDH(Mzon),HEDD(Nfreq),HEDRAD,
     * CLIGHT,CKRAD,UFREQ,CFLUX,CCL,CLUM,CLUMF,CIMP,
     * NTHICK(NFREQ),NTHNEW(NFREQ),bolM,NCND,KRAD,NFRUS
      COMMON/RADOLD/HEDOLD,HINEDD,EDTM
      Common/newedd/EddN(Mzon,Nfreq),HEdN(Nfreq),tfeau
      Common/oldedd/EddO(Mzon,Nfreq),HEdo(Nfreq),trlx
      Common/cnlast/Cnlast
      Common/Dhap/DHaphR(Mzon,Nfreq)
      COMMON/BAND/FREQ(NFREQ+1),FREQMN(NFREQ),WEIGHT(130),
     * HAPPAL(NFREQ),HAPABSRON(NFREQ),HAPABS(NFREQ),DLOGNU(NFREQ)
      Integer dLfrMax,indfreq,NFRUSED
      Common/observer/wH(Mfreq),cH(Mfreq),zerfr,Hcom(Mfreq),
     * Hobs(Mfreq),freqob(Mfreq),dLfrMax
      Common/famu/fstatic(0:NP+1,Nfreq),fobs_corr(0:NP+1,Mfreq),
     * fcom(0:NP+1,Mfreq),amustatic(0:NP+1)
      Common/rays/Pray(0:Np+1),fout(0:NP+1,Mfreq),abermu(0:NP+1),
     * NmuNzon
      COMMON/LIM/Uplim,Haplim
      COMMON/AMM/DMIN,DM(Mzon),DMOUT,AMINI,AM(Mzon),AMOUT
      COMMON/Centr/RCE,Nzon
      COMMON/InEn/AMHT,EBurst,tBurst,tbeght
      COMMON/RADPUM/AMNI,XMNi,XNi,KmNick
      COMMON/RADGAM/FJgam(Mzon,2),toldg,tnewg
      COMMON/RADGlg/FJglog(Mzon,2)
      COMMON/CHEM/CHEM0(Mzon),RTphi(0:Mzon+1),EpsUq
      COMMON/REGIME/NREG(Mzon)
      double precision NRT
      COMMON/AQ/AQ,BQ,DRT,NRT
      COMMON/AZNUC/ACARB,ZCARB,ASI,ZSI,ANI,ZNI,QCSI,QSINI
      COMMON/QNRGYE/QNUC,RGASA,YELECT
      COMMON/CKN1/CK1,CK2,CFR,CRAP,CRAOLD
      COMMON/EVAL/EVALJA,BADSTE,OLDJAC
      COMMON/RadP/RadP
      COMMON/ARG/TP,PL,CHEM,LST,KENTR,JURS
      COMMON/RESULT/P,Egas,Sgas,ENG,CAPPA,PT,ET,ST,ENGT,CAPT,NZR
      COMMON/ABUND/XYZA,Yat(Natom)
      COMMON/AZ/AS,ZS,SCN
      COMMON/STR/PPL,EPL,SPL,ENGPL,CAPPL,CP,GAM,DA,DPE,DSE,DSP,BETgas
      COMMON/XELECT/XE,XET,XEPL,PE,Ycomp
      COMMON/URScap/Tpsqrt,Psicap,Scap,ScapT,ScapPl,ZMean,YZMean,
     * ZMT,ZMPl,YZMT,YZMPl
      COMMON/BURNCC/CC,CCTP,CCPL,YDOT
      COMMON/ABarr/YABUN(Natom,Mzon)
      COMMON/UNSTL/UL,UPRESS,UE,UEPS,UCAP,UTIME,UV,UFLUX,UP
      COMMON/TAIL/KTAIL
      COMMON/UNINV/UPI,UEI
      COMMON/UNBSTL/UR,UM,UEPRI,ULGP,ULGE,ULGV,ULGTM,ULGEST,ULGFL,
     * ULGCAP,ULGEPS
      COMMON/CONUR/EIT,DST,BBRCNR(5)
      COMMON/BAL/ELB(MAXDER+1),YENTOT(MAXDER+1),ETOT0,ELVOL,ELSURF,
     * ELTOT,TPSURF,HOLDBL,ELOST,EKO,RADBEG
      common/NSTEP/NSTEP,NDebug,MAXER,IOUT,NOUT
      common/CREAD/TAUOLD,NSTMAX,MBATCH,MAXORD
      common/debug/LfrDebug,Nperturb,Kbad
      COMMON/TAU/TAU(Mzon+1),FLUX(Mzon)
      common/tauubvri/tauU(Mzon),tauB(Mzon),tauV(Mzon),tauR(Mzon),
     * tauI(Mzon)
      COMMON/PHOT/XJPH,DMPH,RPH,TPH,PLPH,VPH,CHEMPH,GRVPH,HP,JPH
      REAL*4 WORK(Mzon+2,NFREQ),WRK(Mzon,4)
      REAL*8 WRKX(Mzon),WORKX(Mzon+2)
      COMMON/STEPD/WRKX,WORKX,TPHOT,TEFF,WORK,WRK,NPHOT,NZM
      Common/RUTP/Ry(Mzon),Uy(Mzon),Ty(Mzon),Press(Mzon),Rho(Mzon)
      COMMON/TOO/TOO,KO,KNTO,TO(KOMAX),STO(KOMAX),NTO(KOMAX)
      Real Tcurv
      REAL*8 Flsave
      Common/Curve/tcurv(8,Lcurdm),Depos(Lcurdm),Flsave(MFREQ+1,Lcurdm),
     * NFRUSED(Lcurdm),Lsaved
      Common/BEGR/BEGRUN
      CHARACTER*80 Model,Sumprf,Sumcur,Depfile,Flxfile,Opafile
      COMMON/Files/Model,Sumprf,Sumcur,Depfile,Flxfile
      Common/ABGrap/NSTA,NSTB,TcurA,TcurB,Givdtl
      REAL*8 MBOL,MU,MB,MV,MR,MI,MBOL1
      COMMON/COLOR/MBOL,MU,MB,MV,MR,MI,UMB,BMV,MBOL1,
     * LubvU,LubvB,LubvV,LubvR,LubvI,Lyman
      COMMON/DETAIL/QRTarr(Mzon),UUarr(Mzon),ArrLum(Mzon),Acc(Mzon)
      Common/XYZ/XA,YA,URM
      common/ubvwrk/indfreq(NPTSMAX,5),freqfind
      real*4 hptabab,hptababron,hptabsc,hpsavsc
      Common/Opsave/hpsavsc(Nfreq,14,14,Mzon/(Mzon/50)+1,6)
      Common/OpBand/TpTab(14),RhoTab(14),STab(6),Wavel(Nfreq),
     * YATab(Natom),hptabab(Nfreq,14,14,Mzon/(Mzon/50)+1,2),
     * hptababron(Nfreq,14,14,Mzon/(Mzon/50)+1,2),
     * hptabsc(Nfreq,14,14,Mzon/(Mzon/50)+1,2),Msta,Nrho,Ntp,im
      Common/tintrp/stmlog(6),tdlog,thaplog1,thaplog2,istold,Opafile
      Common/dumfreq/dumFreq(Nfreq+1),dumFreqmn(Nfreq),dumwavel(Nfreq)
      Common/Hydro/dm0,dm1,dm2,Rodm,RSodm,R0,R1,R2,RSm1,RS0,RS1,RS2,
     * RC0,RC1,RC2,Rcinv0,RCinv1,RCinv2,U0,U1,U2,Q1,Q2,QU1,QU2,UDIVR,
     * UU1,UU2,UQ1,UQ2,AQ1,AQ2,QUHALF
      Common/Termo/PL0,PL1,PL2,ET1,ET2,Tp0,Tp1,Tp2,PQ1,PQ2,PQpl1,PQpl2,
     * PT1,PT2,TPTQ1,TPTQ2,TpT1,TpT2,Tp0up4,Tp1up4,Tp2up4,PTPL1,PTPL2,
     * PTT1,PTT2,ETPL1,ETPL2,ETT1,ETT2,DMETIN,CDMETI,CK2ET1,HEATRA,
     * FLUM,FIMP,DTPOLD,ENG0,ENG1,ENG2,ENGPL1,ENGPL2,ENGT1,ENGT2
      Common/Tratst/TOTJ,TOTW,TOTWPR
      Common/Convo/PP0,PP1,PP2,CP0,CP1,CP2,GRA0,GRA1,GRA2,VCSQ0,VCSQ1,
     * FC0,FC1,ELMIX0,ELMIX1,CFC0,CFC1,CPPL0,CPPL1,CPPL2,CPT0,CPT1,
     * CPT2,GRAPL0,GRAPL1,GRAPL2,GRAT0,GRAT1,GRAT2,PRPL0,PRPL1,PRPL2,
     * PRT0,PRT1,PRT2
      Common/Fluxo/tau1(Nfreq),tau2(Nfreq),FL0,FL1,Flcor1,Flcor2,
     * Fllf0,Flrt0,Fllf1,Flrt1,FLcore,CAPcor,CAP0,CAP1,CAP2,CAP1D,
     * CAP1T,CAPT0,CAPT1,CAPT2,CAPPL0,CAPPL1,CAPPL2,CM0INV,CM1INV
      Common/Transo/DJNU(NFREQ),B24(NFREQ),DFH(NFREQ),DFJ(NFREQ),
     * DUR(NFREQ),DFJDPL(NFREQ),DFHDPL(NFREQ),HAPL(NFREQ),
     * HAPL1(NFREQ),HAPL2(NFREQ),HAPL1T(NFREQ),HAPL2T(NFREQ),
     * HAPL1D(NFREQ),HAPL2D(NFREQ),HAPH(NFREQ),HAPH1(NFREQ),
     * HAAB(NFREQ),HAAB1(NFREQ),HAAB2(NFREQ),HAAB1T(NFREQ),
     * HAAB2T(NFREQ),HAAB1D(NFREQ),HAAB2D(NFREQ),FHcore(NFREQ),
     * BLCKD(NFREQ)
      Common/Burno/YDOT1,YDOT2,CCPL1,CCPL2,CCTP1,CCTP2,AS1,AS2,
     * YCARB1,YCARB2
      Common/FRAD/FRADJ(Mzon,Nfreq),FRADH(Mzon,Nfreq)
      Common/FSFD/FS(0:NP+1,Mzon),FD(0:NP,Mzon)
      COMMON/JSAVE/ASAVE(NZ),IRS(NZ),ICS(NZ)
      Common/Volanm/Ryzer,Kmcor
      Dimension EL(13),TQ(4)
      Real*8 FP
      External FP
      Integer i,j,k,l,im0,iis

      Write(*,'(A)') '# MESA 26.4.1 (r26.4.1) STELLA S1c-2 oracle'
      Write(*,'(A)') '# Compiler: GNU Fortran (GCC) 15.2.0'
      Write(*,'(A)') '# Flags: -c -O2 -ffixed-line-length-132 -w -fno-automatic'
      Write(*,'(A)') '# MESA SDK: x86_64-linux-26.6.1'

      call init_base()

      ! 1. COSET
      HNT(1)=0.25d0; HNT(2)=0.20d0; HNT(3)=0.18d0; HNT(4)=0.15d0
      HNT(5)=0.12d0; HNT(6)=0.10d0; HNT(7)=0.08d0
      call dump_coset(1,1,5,0)
      call dump_coset(1,4,5,0)
      call dump_coset(1,12,12,0)
      call dump_coset(2,1,5,0)
      call dump_coset(2,3,5,0)
      call dump_coset(2,5,5,0)
      call dump_coset(3,1,5,1)
      call dump_coset(3,3,5,1)
      call dump_coset(3,5,5,0)

      ! 2. RESCAL
      H=0.1d0; HMIN=0.05d0; HMAX=0.5d0; N=6
      do j=1,4
        do i=1,6
          Y(i,j)=dble(i*10+j)*0.125d0
        enddo
      enddo
      RH=0.1d0; RC=2.0d0
      call RESCAL(Y,NYDIM,RH,10.0d0,RC,4)
      Write(*,'(A,1X,Z16.16,1X,Z16.16,1X,Z16.16)')
     * 'RESCAL_CLAMP', zbits(RH), zbits(H), zbits(RC)
      do j=2,4
        do i=1,6
          Write(*,'(A,I2,I2,1X,Z16.16)') 'RESCAL_CLAMP_Y ',i,j,
     *     zbits(Y(i,j))
        enddo
      enddo
      H=0.1d0; RH=1.5d0; RC=2.0d0
      call RESCAL(Y,NYDIM,RH,10.0d0,RC,4)
      Write(*,'(A,1X,Z16.16,1X,Z16.16,1X,Z16.16)')
     * 'RESCAL_FREE', zbits(RH), zbits(H), zbits(RC)
      do j=2,4
        do i=1,6
          Write(*,'(A,I2,I2,1X,Z16.16)') 'RESCAL_FREE_Y ',i,j,
     *     zbits(Y(i,j))
        enddo
      enddo

      ! 3. UBV & FP (TPH in Kelvin in ubv.f:95)
      TPH=10000.0d0; RPH=5.0d0
      call UBV
      Write(*,'(A,4(1X,Z16.16))') 'UBV_HOT',
     * zbits(MBOL),zbits(MU),zbits(MB),zbits(MV)
      Write(*,'(A,1X,Z16.16)') 'FP_HOT', zbits(FP(0.5d0))
      TPH=50.0d0; RPH=5.0d0
      call UBV
      Write(*,'(A,4(1X,Z16.16))') 'UBV_COLD',
     * zbits(MBOL),zbits(MU),zbits(MB),zbits(MV)
      Write(*,'(A,1X,Z16.16)') 'FP_COLD', zbits(FP(0.31825683d0))

      ! 4. ubvnew
      call ubvnew
      Write(*,'(A,5(1X,Z16.16))') 'UBVNEW',
     * zbits(MU),zbits(MB),zbits(MV),zbits(MR),zbits(MI)

      ! 5. VOLEN (two calls verifying -fno-automatic Ivol/Kmcor/XNianm)
      call init_base()
      KNadap=5; t=0.5d0; NREG(2)=3; Kmnick=3
      FJgam(2,1)=0.7d0; FJgam(2,2)=0.9d0; toldg=0.2d0; tnewg=0.4d0
      t_sec_tmp=t*UTIME
      tbeght=t_sec_tmp*0.5d0; tburst=t_sec_tmp*1.0d0
      AMHT=(AM(2)-AMINI)*UM*1.5d0; EBurst=2.5d0
      call VOLEN(2)
      Write(*,'(A,I4,3(1X,Z16.16))') 'VOLEN_1',Kmcor,
     * zbits(ENG),zbits(ENGT),zbits(ENGPL)
      KNadap=-4; NREG(6)=3; XNifor(6)=0.12d0
      FJgam(6,2)=0.65d0
      t=0.4d0; tbeght=0.0d0; tburst=t*UTIME*2.0d0
      AMHT=((AM(5)-AMINI)+(AM(6)-AMINI))*0.5d0*UM; EBurst=1.7d0
      call VOLEN(6)
      Write(*,'(A,I4,3(1X,Z16.16))') 'VOLEN_2',Kmcor,
     * zbits(ENG),zbits(ENGT),zbits(ENGPL)

      ! 6. HAPPA
      call init_base()
      KNadap=5; SCAT=.true.; kmhap=3; TP=0.008d0; PL=1.2d-2
      call HAPPA
      do l=1,NFREQ
        if (l.eq.1.or.l.eq.10.or.l.eq.20.or.l.eq.40) then
          Write(*,'(A,I2,2(1X,Z16.16))') 'HAPPA_5 ',l,
     *     zbits(HAPPAL(l)),zbits(HAPABS(l))
        endif
      enddo
      KNadap=6; SCAT=.false.; kmhap=15; TP=0.05d0; PL=5.0d-3
      call HAPPA
      do l=1,NFREQ
        if (l.eq.1.or.l.eq.10.or.l.eq.20.or.l.eq.40) then
          Write(*,'(A,I2,2(1X,Z16.16))') 'HAPPA_6 ',l,
     *     zbits(HAPPAL(l)),zbits(HAPABS(l))
        endif
      enddo

      ! 7. OPACIT (exercises oparon.f:119-123 Tp+2*DTp quirk, interior table cell)
      call init_base()
      KNadap=5; SCAT=.true.; kmhap=3; TP=0.5d0; PL=1.0d-1
      XE=0.5d0; XET=0.2d0; XEPL=-0.1d0
      call Opacit
      Write(*,'(A,6(1X,Z16.16))') 'OPARON',
     * zbits(CAPPA),zbits(CAPT),zbits(CAPPL),
     * zbits(HAPPAL(1)),zbits(HAPPAL(20)),zbits(HAPPAL(40))

      ! 8. Gdepos (KNadap=5 and KNadap=-5; optically thin/moderate zones so incnd < Nzon)
      call init_base()
      do k=1,Nzon
        Rho(k)=1.0d-8*(10.0d0-dble(k))
      enddo
      KNadap=5; t=1.2d0; toldg=0.0d0; tnewg=0.0d0; Kmnick=3
      call Gdepos
      Write(*,'(A,2(1X,Z16.16))') 'GDEP_1_T',zbits(toldg),zbits(tnewg)
      do k=1,8
        Write(*,'(A,I2,1X,Z16.16)') 'GDEP_1_FJ ',k,zbits(FJgam(k,2))
      enddo
      do k=0,29,5
        Write(*,'(A,I2,1X,Z16.16)') 'GDEP_1_FC ',k,zbits(fcom(k,1))
      enddo
      KNadap=-5; t=1.5d0; toldg=1.0d0; tnewg=1.2d0
      call Gdepos
      Write(*,'(A,2(1X,Z16.16))') 'GDEP_2_T',zbits(toldg),zbits(tnewg)
      do k=1,8
        Write(*,'(A,I2,2(1X,Z16.16))') 'GDEP_2_FJ ',k,
     *   zbits(FJgam(k,1)),zbits(FJgam(k,2))
      enddo

      ! 9. NTH & SMOOTH
      call init_base()
      call NTH(2)
      Write(*,'(A,I2)') 'NTH_NEEDBR', merge(1,0,NEEDBR)
      do l=1,NFREQ
        if (l.eq.1.or.l.eq.10.or.l.eq.20.or.l.eq.40) then
          Write(*,'(A,I2,2(1X,I4))') 'NTH_IDX ',l,NTHICK(l),NTHNEW(l)
        endif
      enddo
      do k=1,8
        Write(*,'(A,I2,1X,I2)') 'NTH_LT ',k,merge(1,0,LTHICK(1,k))
      enddo
      ! Sharp density jump to trigger both PEEK branches in SMOOTH
      Y(3,1)=0.10d0; Y(4,1)=0.12d0; Y(5,1)=0.14d0
      Y(6,1)=0.145d0; Y(7,1)=0.20d0; Y(8,1)=0.26d0
      DM(4)=0.05d0; DM(5)=0.05d0; DM(6)=0.50d0; DM(7)=0.05d0; DM(8)=0.05d0
      call SMOOTH
      do k=1,8
        Write(*,'(A,I2,1X,Z16.16)') 'SMOOTH_Y ',k,zbits(Y(k,1))
      enddo

      ! 10. TranEq (Km=3,5,7,8 + Ncnd=-1 quirk)
      call init_base()
      call setup_traneq_common()
      KM=3; FRST=.true.
      call TranEq
      call dump_traneq('TRANEQ_K3')
      KM=5; FRST=.false.
      call TranEq
      call dump_traneq('TRANEQ_K5')
      KM=7; FRST=.true.
      call TranEq
      call dump_traneq('TRANEQ_K7')
      KM=8; FRST=.true.
      call TranEq
      call dump_traneq('TRANEQ_K8')
      NCND=-1; KM=5; FRST=.false.; FLOOR(NVARS+1)=1.0d-4
      FSAVE(NVARS*NZON-NCND+KRAD+(NZON-NCND)*0+KM-1)=-0.5d0
      FSAVE(NVARS*NZON-NCND+KRAD+(NZON-NCND)*0+KM)=0.5d0
      call TranEq
      call dump_traneq('TRANEQ_NEG')

      ! 11. Feau (incnd=2 and tretL incnd=6; descending freqob matching begradsep.f:570)
      call init_base()
      do l=1,Mfreq
        freqob(l)=1.5d0*exp(-dble(l-1)*0.08d0)
      enddo
      NCND=2; SCAT=.true.; NSTEP=5; LubvB=12
      call Feau(2,1)
      Write(*,'(A,I4)') 'FEAU_DLFR', dLfrMax
      do l=1,NFREQ
        if (l.eq.1.or.l.eq.12.or.l.eq.20.or.l.eq.40) then
          Write(*,'(A,I2,4(1X,Z16.16))') 'FEAU_1 ',l,
     *     zbits(EddN(5,l)),zbits(HEdN(l)),zbits(FRADJ(5,l)),
     *     zbits(FRADH(5,l))
        endif
      enddo
      Write(*,'(A,1X,Z16.16)') 'FEAU_EDDH', zbits(EDDH(8))
      do l=1,NFRUS+dLfrMax
        if (l.eq.1.or.l.eq.10.or.l.eq.20.or.l.eq.NFRUS+dLfrMax) then
          Write(*,'(A,I2,3(1X,Z16.16))') 'FEAU_OBS ',l,
     *     zbits(Hobs(l)),zbits(wH(l)),zbits(cH(l))
        endif
      enddo
      call Feau(6,1)
      Write(*,'(A,3(1X,Z16.16))') 'FEAU_TRETL',
     * zbits(EddN(7,1)),zbits(HEdN(1)),zbits(FRADJ(8,40))

      ! 12. DHAPH
      call init_base()
      call setup_difmat_fsave()
      call DHAPH
      do k=3,7
        do l=1,NFREQ
          if (l.eq.1.or.l.eq.20.or.l.eq.40) then
            Write(*,'(A,I2,I2,1X,Z16.16)') 'DHAPH ',k,l,
     *       zbits(DHaphR(k,l))
          endif
        enddo
      enddo

      ! 13. DIFMAT + DIFJAC (full 8-zone sweep with EVALJA=.true., EDTM=.true.)
      call init_base()
      call setup_difmat_fsave()
      EVALJA=.true.; EDTM=.true.; KNadap=4; SCAT=.true.
      t=1.25d0; tfeau=1.0d0; trlx=0.5d0; HL=0.02d0
      call DIFMAT
      Write(*,'(A,I6,I6,I6)') 'DIFMAT_META',NZMOD,NFUN,merge(1,0,BADSTE)
      do i=1,NVARS*NZON-NCND+(NZON-NCND)*2*NFRUS
        if (i.le.30.or.mod(i,17).eq.0) then
          Write(*,'(A,I4,1X,Z16.16)') 'DIFMAT_F ',i,zbits(FSAVE(NYDIM+i))
        endif
      enddo
      do i=1,NZMOD
        if (i.le.80.or.mod(i,31).eq.0.or.i.gt.NZMOD-20) then
          Write(*,'(A,I6,I6,I6,1X,Z16.16)') 'DIFJAC_A ',i,
     *     IRS(i),ICS(i),zbits(AJAC(i))
        endif
      enddo

      Stop
      Contains

      Subroutine dump_coset(m,nq,mo,id)
      Integer m,nq,mo,id,ii
      EL=0.0d0; TQ=0.0d0
      call COSET(m,nq,EL,TQ,mo,id)
      Write(*,'(A,I1,A,I2,A,I1)') 'COSET_',m,'_',nq,'_',id
      do ii=1,13
        Write(*,'(A,I2,1X,Z16.16)') '  EL ',ii,zbits(EL(ii))
      enddo
      do ii=1,4
        Write(*,'(A,I1,1X,Z16.16)') '  TQ ',ii,zbits(TQ(ii))
      enddo
      End Subroutine

      Subroutine dump_traneq(tag)
      Character*(*) tag
      Integer l
      Write(*,'(A,4(1X,Z16.16))') tag,
     * zbits(TOTJ),zbits(TOTW),zbits(TOTWPR),zbits(HEATRA)
      do l=1,NFREQ
        if (l.eq.1.or.l.eq.20.or.l.eq.40) then
          Write(*,'(A,A,I2,2(1X,Z16.16))') tag,'_L ',l,
     *     zbits(DFJ(l)),zbits(DFH(l))
        endif
      enddo
      End Subroutine

      Subroutine init_base()
      Integer i,j,k,l,im0,iis
      REAL*8 ulg_tp,ulg_pl,ulg_tm,ulg_p,ulg_v,ulg_e,ulgcap,ulgeps,pi0
      REAL*8 cg0,cms0,csigm0,rsol0
      pi0=3.1415926535897932d+00
      cg0=6.6742800000d-08
      cms0=1.9884000000d+33
      csigm0=5.6704004778d-05
      rsol0=6.9551000000d+10
      ulgcap=0.0d0; ulgeps=13.0d0
      ulg_tp=dlog10(1.0d5); ulg_pl=dlog10(1.0d-6)
      ulg_tm=-(dlog10(4.0d0*pi0*cg0)+ulg_pl)/2.0d0
      ulg_p=ulg_pl+2.0d0*(14.0d0-ulg_tm)
      ulg_v=14.0d0-ulg_tm
      ulg_e=2.0d0*(14.0d0-ulg_tm)
      UV=10.0d0**ulg_v
      UTIME=10.0d0**ulg_tm
      UR=1.0d14
      UP=10.0d0**(ulg_p-7.0d0); UPI=1.0d0/UP
      UE=10.0d0**(ulg_e-13.0d0); UEI=1.0d0/UE
      CK1=(8.0d0/3.0d0)*csigm0*10.0d0**(3.0d0*ulg_tm+4.0d0*(ulg_tp-14.0d0)
     * -2.0d0*ulg_pl-ulgcap)
      CK2=10.0d0**(ulgeps+3.0d0*ulg_tm-28.0d0)
      CFR=2.0d0/(1.5d0*10.0d0**(ulg_pl+14.0d0+ulgcap))
      UM=4.0d0*pi0*10.0d0**(ulg_pl+42.0d0)/cms0
      URM=UR/rsol0
      CLIGHT=2.9979245800d+10/UV
      CKRAD=1.0d-1
      CFLUX=1.0d10
      CCL=2.9979245800d+18
      CLUM=1.0d12
      CLUMF=1.0d11
      CIMP=1.0d-2
      Nzon=8; NFRUS=40; NCND=2; KRAD=(NZON-NCND)*NFRUS
      KNadap=4; SCAT=.true.; RadP=.false.; LST=1; JURS=1; KENTR=0
      RCE=1.0d-2; AMINI=0.0d0; AMOUT=1.0d0; DMOUT=1.0d-4
      TauTol=1.2d0; FitTau=3.0d0; Rvis=0.1d0; Uplim=1.0d0; Haplim=0.1d0
      AQ=2.0d0; NRT=2.0d0; EpsUq=1.0d-3; Kmnick=3; XNi=0.05d0; XMNi=0.05d0
      NSTEP=1; NDebug=1000000; LfrDebug=1; Nperturb=0; Kbad=0
      BADSTE=.false.; EVALJA=.false.; EDTM=.false.; FRST=.false.
      t=1.0d0; toldg=0.0d0; tnewg=0.0d0; tfeau=0.5d0; trlx=1.0d0
      tdlog=0.5d0; thaplog1=0.0d0; thaplog2=1.0d0
      Lsaved=1; LubvB=12

      ! Reset stale /RESULT/ and /RAD/ outputs from prior oracle sections
      ENG=0.0d0; ENGT=0.0d0; ENGPL=0.0d0; CAPPA=0.0d0; CAPT=0.0d0
      CAPPL=0.0d0; P=0.0d0; PT=0.0d0; ET=0.0d0; PPL=0.0d0; EPL=0.0d0
      EDDH=0.0d0; FSAVE=0.0d0; FLCORE=0.0d0; CAPCOR=0.0d0
      ! Single clean log-spaced frequency grid scaled to Tp~0.1-1.0
      do l=1,NFREQ
        FREQMN(l)=0.05d0*exp(dble(l-1)*0.08d0)
        WEIGHT(l)=0.08d0*FREQMN(l)
        DLOGNU(l)=1.0d0/0.08d0
        freqob(l)=FREQMN(l)
        HEDD(l)=0.5d0; HEdN(l)=0.5d0; HEdo(l)=0.45d0
        NTHICK(l)=4; NTHNEW(l)=0
        Flsave(l,1)=1.0d-2*(1.0d0+0.1d0*dble(l))/FREQMN(l)
        DUR(l)=merge(0.05d0,-0.02d0,mod(l,2).eq.0)
      enddo
      Flsave(NFREQ+1,1)=1.0d-3
      do l=NFREQ+1,Mfreq
        freqob(l)=freqob(NFREQ)*exp(dble(l-NFREQ)*0.12d0)
        WEIGHT(l)=WEIGHT(NFREQ)
      enddo
      do i=1,14
        RhoTab(i)=-18.0d0+dble(i-1)*1.2d0
        TpTab(i)=6.0d0+dble(i-1)*0.5d0
      enddo
      do im0=1,Mzon/(Mzon/50)+1
        do i=1,14
          do j=1,14
            do l=1,NFREQ
              do iis=1,2
                hptabab(l,j,i,im0,iis)=real(mod(l+3*j+7*i+11*im0+13*iis,50))*0.06-2.0
                hptabsc(l,j,i,im0,iis)=real(mod(l+5*j+3*i+13*im0+7*iis,50))*0.06-1.5
              enddo
            enddo
          enddo
        enddo
      enddo
      do k=1,Nzon
        Ry(k)=0.05d0+dble(k)*0.12d0
        Uy(k)=0.0005d0*dble(k)
        Ty(k)=0.8d0-dble(k-1)*0.06d0
        DM(k)=0.125d0
        AM(k)=dble(k)*0.125d0
        Rho(k)=3.0d0*DM(k)/(Ry(k)**3-merge(RCE**3,Ry(k-1)**3,k.eq.1))
        CHEM0(k)=0.5d0
        RTphi(k)=0.1d0
        NREG(k)=1
        XNifor(k)=0.05d0
        FJgam(k,1)=0.5d0; FJgam(k,2)=0.6d0
        do i=1,Natom
          YABUN(i,k)=0.0d0
        enddo
        YABUN(1,k)=0.70d0
        YABUN(2,k)=0.075d0
        do l=1,NFREQ
          LTHICK(l,k)=(k.le.4.and.l.le.25)
          EddN(k,l)=0.33d0+0.01d0*dble(k)
          EddO(k,l)=0.35d0+0.005d0*dble(k)
          EDDJ(k,l)=EddN(k,l)
          FRADJ(k,l)=0.1d0
          FRADH(k,l)=0.05d0
          DHaphR(k,l)=0.01d0*dble(l)
        enddo
        Y(k,1)=Ry(k)
        Y(Nzon+k,1)=Uy(k)
        Y(2*Nzon+k,1)=Ty(k)
      enddo
      RTphi(0)=0.1d0; RTphi(Nzon+1)=0.1d0
      do l=1,NFREQ
        do k=NCND+1,Nzon
          Y(NVARS*Nzon-NCND+(Nzon-NCND)*(l-1)+k,1)=0.2d0+0.01d0*dble(k)
          Y(NVARS*Nzon-NCND+KRAD+(Nzon-NCND)*(l-1)+k,1)=0.02d0*dble(k)
        enddo
      enddo
      Yat=0.0d0; Yat(1)=0.70d0; Yat(2)=0.075d0
      ! For ubvnew we need CCL/WL inside FREQMN; patch CCL to 100.0 so CCL/3000..9200 in [0.01,0.033]
      ! Better: match CCL = 1500.0 -> CCL/9200 = 0.163, CCL/3000 = 0.500 (right inside 0.05..1.13!)
      CCL=1500.0d0
      End Subroutine

      Subroutine setup_traneq_common()
      Integer l
      KM=3; NCND=2; Nzon=8; NFRUS=40; KRAD=(NZON-NCND)*NFRUS
      R0=0.25d0; R1=0.38d0; R2=0.52d0
      RS0=R0**2; RS1=R1**2; RS2=R2**2
      RC0=RS0*R0; RC1=RS1*R1; RC2=RS2*R2
      RCinv1=3.0d0/(RC1-RC0); DM1=0.125d0; DM2=0.125d0
      U0=0.01d0; U1=0.02d0; U2=0.03d0
      UDIVR=(RS0*U0+RS1*U1)/(RC0+RC1)
      TP=0.6d0; TP0=0.66d0; PL=1.5d-2
      FLcore=0.2d0; CAPcor=0.4d0
      do l=1,NFREQ
        HAPL(l)=0.5d0+0.02d0*dble(l)
        HAAB(l)=0.3d0+0.01d0*dble(l)
        HAPH(l)=0.4d0+0.015d0*dble(l)
        DUR(l)=merge(0.05d0,-0.02d0,mod(l,2).eq.0)
        BLCKD(l)=0.25d0
        do k=NCND+1,Nzon
          FSAVE(NVARS*Nzon-NCND+(Nzon-NCND)*(l-1)+k)=0.3d0+0.01d0*dble(l)+0.02d0*dble(k)
          FSAVE(NVARS*Nzon-NCND+KRAD+(Nzon-NCND)*(l-1)+k)=0.04d0+0.002d0*dble(l)+0.003d0*dble(k)
        enddo
      enddo
      End Subroutine

      Subroutine setup_difmat_fsave()
      Integer k,l
      NCND=2; Nzon=8; NFRUS=40; KRAD=(NZON-NCND)*NFRUS
      do k=1,Nzon
        FSAVE(k)=Ry(k)
        FSAVE(Nzon+k)=Uy(k)
        FSAVE(2*Nzon+k)=Ty(k)
      enddo
      do l=1,NFRUS
        do k=NCND+1,Nzon
          FSAVE(NVARS*Nzon-NCND+(Nzon-NCND)*(l-1)+k)=0.2d0+0.005d0*dble(l)+0.01d0*dble(k)
          FSAVE(NVARS*Nzon-NCND+KRAD+(Nzon-NCND)*(l-1)+k)=0.03d0+0.001d0*dble(l)+0.002d0*dble(k)
        enddo
      enddo
      End Subroutine

      End Program

      Integer*8 Function zbits(x)
      Real*8 x
      zbits = transfer(x, 0_8)
      Return
      End
