c SPDX-License-Identifier: GPL-3.0-or-later
c
c adipls solver oracle driver (Issue #1301, #171).
c
c Links MESA 26.4.1's built libadipls.a and calls the library's own
c setbcs on a table of cases, writing the inputs ("IN") and every
c output ("OUT") as IEEE-754 binary64 hex records "<tag> <n> <hex>...".
c Integers are written as binary64 values.
c
      subroutine orec(iout,tag,a,n)
      implicit double precision(a-h,o-z)
      character*(*) tag
      dimension a(n)
      write(iout,'(a,1x,i4)',advance='no') tag, n
      do i=1,n
        write(iout,'(1x,z16.16)',advance='no') a(i)
      end do
      write(iout,'(a)') ''
      return
      end
c
c
      program adipls_solver_oracle
      implicit double precision(a-h,o-z)
      parameter(nn=12,iy=8,ncase=76)
      dimension x(nn),y(iy,nn+1),inp(60),rin(60),rout(400),cf(20)
      dimension cs(ncase,13)
      common/rhsdat/ el,ell,alb,els,el1,sig,anres,perfac,data(8),
     *  aa(10,nn)
      common/bcsdat/ fctsbc, fcttbc, istsbc, ibotbc
      common/cincnt/ xmnevn,xfit, fcnorm, eps, epssol, dsigmx, fsig,
     *  dsigre,icow,iturpr,iplneq,iriche,nnwwin, moddet, itmax, irsevn,
     *  nftmax,irsord,iekinr,itsord,imissl,imjssl,imstsl
      common/cnrkbc/ cbc(4,4),cavc(4,4),cavs(4,4),isngbt,isngsf,ibcnrk,
     *  nnq1,nnq2,idgnrk,ibotb1
      common/csexpc/ y11, y13, y21, y23, y31, y33, y41, y43,
     *  yt11, yt13, yt21, yt23, yt31, yt33, yt41, yt43,
     *  yt241, yt243, ytt41, ytt43
      common/cdgsbr/ kdgbcs
      common/cstdio/ istdin, istdou, istdpr, istder
      dimension csr(50), cl(13), sgo(4)
      common/cprcns/ epsprc,epsufl,epsofl,eprufl
      common/ccgrav/ cgrav
      common/cwindw/ eltrw1, eltrw2, sgtrw1, sgtrw2
      common/cmdtst/ iordtr,icaswn, sigwn1, sigwn2, frqwn1, frqwn2,
     *  iorwn1, iorwn2, frlwn1, frlwn2
      dimension xo(41), yo(8,42), aao(10,41), po(10)
      common/rotdat/ em, irotsl
      dimension dsm(4,4), cmc(4), dmo(8), dmi(3), pinf(2)
      character*256 out_path
      dimension ds1h(4,5), shr(24)
      common/cdiagn/ idgrhs, idgrh1, iprdet
c case table: el nibc ibotbc istnrk ig ii icncbc istsb1 data7 anres
c             icow aamode isig (aamode 3: aa(3,1) just above 0.1d0)
      data (cs(1,j),j=1,13)/2.d0,2,0,0,1,4,1,1,-1.d0,0.d0,0,0,0/
      data (cs(2,j),j=1,13)/2.d0,2,0,0,2,2,2,0,-1.d0,0.d0,0,0,0/
      data (cs(3,j),j=1,13)/0.d0,2,0,0,1,2,1,1,-1.d0,0.d0,0,0,0/
      data (cs(4,j),j=1,13)/0.d0,2,0,1,1,2,1,0,-1.d0,0.d0,1,0,0/
      data (cs(5,j),j=1,13)/3.d0,2,0,1,1,4,1,1,-1.d0,0.d0,0,0,0/
      data (cs(6,j),j=1,13)/1.d0,2,0,1,1,2,1,0,-1.d0,0.d0,0,0,0/
      data (cs(7,j),j=1,13)/2.d0,5,0,0,1,4,1,1,-1.d0,0.d0,0,0,0/
      data (cs(8,j),j=1,13)/2.d0,5,1,0,1,4,1,1,-1.d0,0.d0,0,0,0/
      data (cs(9,j),j=1,13)/2.d0,5,2,0,1,4,1,0,-1.d0,0.d0,0,0,0/
      data (cs(10,j),j=1,13)/2.d0,5,3,1,1,2,1,0,-1.d0,0.d0,0,0,0/
      data (cs(11,j),j=1,13)/0.d0,5,0,0,1,2,1,1,-1.d0,0.d0,0,0,0/
      data (cs(12,j),j=1,13)/2.d0,5,0,0,1,4,1,1,-1.d0,0.d0,0,1,0/
      data (cs(13,j),j=1,13)/0.d0,5,2,0,1,2,1,0,-1.d0,0.d0,0,0,0/
      data (cs(14,j),j=1,13)/2.d0,2,0,0,1,4,1,1,1.5d0,0.d0,0,0,0/
      data (cs(15,j),j=1,13)/2.d0,2,0,0,2,4,1,1,1.5d0,1.d0,0,0,0/
      data (cs(16,j),j=1,13)/2.d0,2,0,0,1,4,1,1,0.d0,0.d0,0,0,0/
      data (cs(17,j),j=1,13)/0.d0,2,0,0,1,2,1,1,1.5d0,0.d0,0,0,0/
      data (cs(18,j),j=1,13)/0.d0,2,0,0,1,2,1,1,0.d0,0.d0,0,0,0/
      data (cs(19,j),j=1,13)/2.d0,2,0,1,1,4,1,1,1.5d0,0.d0,0,0,0/
      data (cs(20,j),j=1,13)/2.d0,2,0,1,1,2,1,1,1.5d0,0.d0,0,0,0/
      data (cs(21,j),j=1,13)/0.d0,2,0,1,1,2,1,1,1.5d0,0.d0,0,0,0/
      data (cs(22,j),j=1,13)/2.d0,2,0,0,1,4,1,9,-1.d0,0.d0,0,0,0/
      data (cs(23,j),j=1,13)/2.d0,2,0,0,1,4,1,1,-1.d0,0.d0,0,2,0/
      data (cs(24,j),j=1,13)/0.d0,2,0,0,1,2,1,0,-1.d0,0.d0,0,0,0/
      data (cs(25,j),j=1,13)/2.d0,5,0,0,2,4,2,1,-1.d0,0.d0,1,0,1/
      data (cs(26,j),j=1,13)/2.d0,2,0,0,1,4,1,1,0.575d0,0.d0,0,0,0/
      data (cs(27,j),j=1,13)/2.d0,2,0,0,2,4,1,1,0.694d0,1.d0,0,0,0/
      data (cs(28,j),j=1,13)/2.d0,2,0,1,1,4,1,1,3.233d0,0.d0,0,0,0/
      data (cs(29,j),j=1,13)/2.d0,2,0,1,1,2,1,1,3.748d0,0.d0,0,0,0/
      data (cs(30,j),j=1,13)/2.d0,2,0,0,1,4,1,1,3.677d0,0.d0,0,0,0/
      data (cs(31,j),j=1,13)/2.d0,2,0,1,1,4,1,1,3.677d0,0.d0,0,0,0/
      data (cs(32,j),j=1,13)/2.d0,2,0,0,2,4,1,1,1.768d0,1.d0,0,0,0/
      data (cs(33,j),j=1,13)/2.d0,2,0,1,1,4,1,1,3.482d0,0.d0,0,0,0/
      data (cs(34,j),j=1,13)/2.d0,2,0,0,1,4,1,1,3.482d0,0.d0,0,0,0/
      data (cs(35,j),j=1,13)/2.d0,2,0,0,2,4,1,1,3.677d0,1.d0,0,0,0/
      data (cs(36,j),j=1,13)/2.d0,2,0,1,1,4,1,1,0.575d0,0.d0,0,0,0/
      data (cs(37,j),j=1,13)/2.d0,2,0,0,1,4,1,1,3.233d0,0.d0,0,0,0/
      data (cs(38,j),j=1,13)/2.d0,2,0,0,2,4,1,1,3.748d0,1.d0,0,0,0/
      data (cs(39,j),j=1,13)/2.d0,2,0,1,1,2,1,1,3.677d0,0.d0,0,0,0/
      data (cs(40,j),j=1,13)/2.d0,2,0,0,2,4,1,1,3.233d0,1.d0,0,0,0/
      data (cs(41,j),j=1,13)/2.d0,2,0,1,1,2,1,1,3.233d0,0.d0,0,0,0/
      data (cs(42,j),j=1,13)/0.d0,2,0,0,1,2,1,1,3.233d0,0.d0,0,0,0/
      data (cs(43,j),j=1,13)/0.d0,2,0,0,1,2,1,1,3.748d0,0.d0,0,0,0/
      data (cs(44,j),j=1,13)/0.d0,2,0,1,1,2,1,1,3.233d0,0.d0,0,0,0/
      data (cs(45,j),j=1,13)/0.d0,2,0,1,1,2,1,1,3.748d0,0.d0,0,0,0/
      data (cs(46,j),j=1,13)/3.6620000000000004d0,2,0,0,2,2,2,0,-1.d0,0.
     *d0,0,0,0/
      data (cs(47,j),j=1,13)/3.6620000000000004d0,5,0,0,2,4,2,1,-1.d0,0.
     *d0,1,0,1/
      data (cs(48,j),j=1,13)/7.182d0,2,0,0,2,2,2,0,-1.d0,0.d0,0,0,0/
      data (cs(49,j),j=1,13)/7.182d0,5,0,0,2,4,2,1,-1.d0,0.d0,1,0,1/
      data (cs(50,j),j=1,13)/2.d0,2,0,0,1,4,1,1,1.0248701162206562d0,0.d
     *0,0,0,0/
      data (cs(51,j),j=1,13)/0.d0,2,0,0,1,2,1,1,1.389408739952403d0,0.d0
     *,0,0,0/
      data (cs(52,j),j=1,13)/2.d0,2,0,0,1,4,1,1,1.1819486900792415d0,0.d
     *0,0,0,0/
      data (cs(53,j),j=1,13)/2.d0,2,0,0,1,4,1,1,0.42311936791613564d0,0.
     *d0,0,0,0/
      data (cs(54,j),j=1,13)/2.d0,2,0,0,2,4,1,1,2.7206842182093016d0,1.d
     *0,0,0,0/
      data (cs(55,j),j=1,13)/0.d0,2,0,0,1,2,1,1,0.3925045953491929d0,0.d
     *0,0,0,0/
      data (cs(56,j),j=1,13)/2.d0,2,0,0,2,4,1,1,1.691720736196334d0,1.d0
     *,0,0,0/
      data (cs(57,j),j=1,13)/1.d-6,2,0,0,1,4,1,1,-1.d0,0.d0,0,0,0/
      data (cs(58,j),j=1,13)/1.d-6,2,0,0,1,4,1,1,1.5d0,0.d0,0,0,0/
      data (cs(59,j),j=1,13)/0.d0,2,0,0,1,2,1,1,-1.d0,0.d0,0,3,0/
      data (cs(60,j),j=1,13)/2.d0,2,0,0,1,4,1,1,-1.d0,0.d0,0,3,0/
      data (cs(61,j),j=1,13)/2.d0,2,0,0,1,4,1,1,1.000000006d-10,0.d0,0,0
     *,0/
      data (cs(62,j),j=1,13)/0.d0,2,0,0,1,2,1,1,1.000000006d-10,0.d0,0,0
     *,0/
      data (cs(63,j),j=1,13)/2.d0,2,0,0,1,4,1,1,0.5225787518934399d0,0.d
     *0,0,0,0/
      data (cs(64,j),j=1,13)/2.d0,2,0,0,2,4,1,1,0.3870294553756309d0,1.d
     *0,0,0,0/
      data (cs(65,j),j=1,13)/2.d0,2,0,0,1,4,1,1,0.7460833091522507d0,0.d
     *0,0,0,0/
      data (cs(66,j),j=1,13)/3.d0,2,0,0,1,4,1,1,0.5350424194098942d0,0.d
     *0,0,0,0/
c case 67: radial with ibotbc = 3 (setbcs.n.d.f:212-214)
      data (cs(67,j),j=1,13)/0.d0,5,3,0,1,2,1,1,-1.d0,0.d0,0,0,0/
c cases 68-76 (#1301 review): setbcs.n.d.f:352 with 1e-6 < el < 1
c (el.gt.1 false), and the `save`d locals read before they are written:
c ibotbc outside 0..3 on a truncated model (c11, c21 from the previous
c call, :163-232), and radial surface calls with ii = 4 or a singular
c radial surface (c31, c33, c41, c43 and us from earlier calls,
c :472-502, :631-657, :733-745)
      data (cs(68,j),j=1,13)/0.5d0,2,0,0,1,4,2,0,-1.d0,0.d0,0,0,0/
      data (cs(69,j),j=1,13)/0.5d0,2,0,0,2,4,2,0,-1.d0,0.d0,0,0,0/
      data (cs(70,j),j=1,13)/2.d0,5,3,0,1,4,1,1,-1.d0,0.d0,0,0,0/
      data (cs(71,j),j=1,13)/2.d0,5,4,0,1,4,1,1,-1.d0,0.d0,0,0,0/
      data (cs(72,j),j=1,13)/2.d0,5,4,1,1,2,1,1,-1.d0,0.d0,0,0,0/
      data (cs(73,j),j=1,13)/0.d0,5,5,0,1,2,1,1,-1.d0,0.d0,0,0,0/
      data (cs(74,j),j=1,13)/0.d0,5,1,0,1,4,1,1,-1.d0,0.d0,0,0,0/
      data (cs(75,j),j=1,13)/2.d0,2,0,0,1,4,1,1,0.d0,0.d0,0,0,0/
      data (cs(76,j),j=1,13)/0.d0,5,1,0,1,4,1,1,1.5d0,0.d0,0,0,0/
      istdpr=0
      istdou=0
      call get_command_argument(1, out_path)
      iout=20
      open(iout, file=trim(out_path), status='replace')
      write(iout,'(a)') '# MESA r26.4.1 ADIPLS solver oracle output'//
     *  ' (linked libadipls.a, #1301)'
      do ic=1,ncase
        el=cs(ic,1)
        nibc=nint(cs(ic,2))
        ibotbc=nint(cs(ic,3))
        istnrk=nint(cs(ic,4))
        ig=nint(cs(ic,5))
        ii=nint(cs(ic,6))
        icncbc=nint(cs(ic,7))
        istsb1=nint(cs(ic,8))
        an7=cs(ic,9)
        anres=cs(ic,10)
        icow=nint(cs(ic,11))
        iamode=nint(cs(ic,12))
        isig=nint(cs(ic,13))
        ell=el*(el+1.d0)
        els=sqrt(ell)
        alb=0.6d0
        el1=el-1.d0
        sig=2.5d0
        perfac=0.d0
        fctsbc=0.3d0
        fcttbc=0.4d0
        istsbc=1
        do j=1,8
          data(j)=0.d0
        end do
        data(1)=1.d33
        data(2)=7.d10
        data(3)=1.d0
        data(5)=0.35d0
        data(6)=0.9d0
        data(7)=an7
        do n=1,nn
          x(n)=dble(n-1)/dble(nn-1)
          xx=x(n)
          aa(1,n)=1.d0+xx*xx
          aa(2,n)=0.5d0+0.2d0*xx
          aa(3,n)=1.6d0+0.01d0*xx
          aa(4,n)=0.3d0-0.2d0*xx
          aa(5,n)=3.d0-2.5d0*xx*xx
          aa(6,n)=1.d0
          aa(7,n)=0.d0
          aa(8,n)=0.d0
          aa(9,n)=0.d0
          aa(10,n)=1.d0+0.1d0*xx
        end do
        if(iamode.eq.1) then
          do n=1,nn
            aa(4,n)=20.d0
          end do
        else if(iamode.eq.2) then
          aa(1,nn)=100.d0
          aa(2,nn)=3.d0
        else if(iamode.eq.3) then
          aa(3,1)=0.1000000001d0
        end if
        do j=1,iy
          do n=1,nn+1
            y(j,n)=0.d0
          end do
        end do
        do i=1,4
          do j=1,4
            cbc(i,j)=0.d0
            cavc(i,j)=0.d0
            cavs(i,j)=0.d0
          end do
        end do
        isngbt=0
        isngsf=0
        ibotb1=0
        y11=0.d0
        y13=0.d0
        y21=0.d0
        y23=0.d0
        y31=0.d0
        y33=0.d0
        y41=0.d0
        y43=0.d0
        yt11=0.d0
        yt13=0.d0
        yt21=0.d0
        yt23=0.d0
        yt31=0.d0
        yt33=0.d0
        yt41=0.d0
        yt43=0.d0
        yt241=0.d0
        yt243=0.d0
        ytt41=0.d0
        ytt43=0.d0
        kdgbcs=0
        nd=0
        ny=0
c inputs record: el ell alb els sig anres data(1:8) nibc ibotbc istnrk
c ig ii icncbc istsb1 icow fctsbc fcttbc isig  (25 values)
        rin(1)=el
        rin(2)=ell
        rin(3)=alb
        rin(4)=els
        rin(5)=sig
        rin(6)=anres
        do j=1,8
          rin(6+j)=data(j)
        end do
        rin(15)=nibc
        rin(16)=ibotbc
        rin(17)=istnrk
        rin(18)=ig
        rin(19)=ii
        rin(20)=icncbc
        rin(21)=istsb1
        rin(22)=icow
        rin(23)=fctsbc
        rin(24)=fcttbc
        rin(25)=isig
        call orec(iout,'IN',rin,25)
        call orec(iout,'AA',aa,10*nn)
        call setbcs(x,y,iy,nn,nibc,icncbc,istsb1,ii,ig,nd,ny,isig,
     *    istnrk)
        call orec(iout,'Y',y,iy*(nn+1))
        rout(1)=nd
        rout(2)=ny
        rout(3)=istsb1
        rout(4)=kdgbcs
        rout(5)=ibotbc
        rout(6)=isngbt
        rout(7)=isngsf
        rout(8)=ibotb1
        call orec(iout,'S',rout,8)
        call orec(iout,'CBC',cbc,16)
        call orec(iout,'CAVC',cavc,16)
        call orec(iout,'CAVS',cavs,16)
        cf(1)=y11
        cf(2)=y13
        cf(3)=y21
        cf(4)=y23
        cf(5)=y31
        cf(6)=y33
        cf(7)=y41
        cf(8)=y43
        cf(9)=yt11
        cf(10)=yt13
        cf(11)=yt21
        cf(12)=yt23
        cf(13)=yt31
        cf(14)=yt33
        cf(15)=yt41
        cf(16)=yt43
        cf(17)=yt241
        cf(18)=yt243
        cf(19)=ytt41
        cf(20)=ytt43
        call orec(iout,'CSX',cf,20)
c shtint (mdintg = 1) from the setbcs result, when 0 < data(7) < 1 and
c ii = 4, so that t**anres is taken out of y4 (shtint.c.d.f:150)
        if(data(7).gt.0.d0.and.data(7).lt.1.d0.and.ii.eq.4) then
          do j=1,20
            ds1h(mod(j-1,4)+1,(j-1)/4+1)=0.d0
          end do
          shdd=7.d0
          shdet=0.d0
          kev1=4
          kfit=7
          call shtint(x,y,iy,1,nibc,nn,kev1,nd,ny,1,ii,ig,kfit,1,
     *      shdet,shdd,ds1h,kiord,kicry)
          shr(1)=shdet
          shr(2)=shdd
          shr(3)=kiord
          shr(4)=kicry
          do j=1,16
            shr(4+j)=ds1h(mod(j-1,4)+1,(j-1)/4+1)
          end do
          call orec(iout,'SHT',shr,20)
          call orec(iout,'SHY',y,iy*(nn+1))
        end if
      end do
c signew: summary file on unit 30, sequential calls
      epsprc=1.d-13
      epsufl=1.d-37
      epsofl=1.d0/epsufl
      eprufl=sqrt(epsufl)
      cgrav=6.67428d-8
      data(1)=1.989d33
      data(2)=6.957d10
      open(30,file='signew_summary.bin',form='unformatted',
     *  status='replace')
      nrec=8
      do ir=1,nrec
        do j=1,50
          csr(j)=0.d0
        end do
        csr(2)=2.d0
        csr(25)=1.d0
        if(ir.eq.1) then
          csr(2)=0.5d0
        else if(ir.le.4) then
          csr(18)=0.d0
          csr(19)=dble(ir-1)
          csr(20)=1.1d0*(ir-1)+0.2d0*(ir-1)**2
        else if(ir.le.7) then
          csr(18)=1.d0
          csr(19)=dble(ir-4)
          csr(20)=1.7d0*(ir-4)+0.1d0*(ir-4)**2
        else
          csr(18)=2.d0
          csr(19)=2.d0
          csr(20)=3.3d0
        end if
        csr(27)=0.001d0*ir
        call orec(iout,'SREC',csr,50)
        write(30) csr
      end do
      close(30)
      open(30,file='signew_summary.bin',form='unformatted',
     *  status='old')
      sgtrw1=0.d0
      sgtrw2=100.d0
      eltrw1=-1.d0
      eltrw2=10.d0
      iordtr=-99
c call table: itrsig nsig iselct inomde el sgtrw2
      do icl=1,28
        itrsig=2
        iselct=1
        el=0.d0
        nsg=1
        sgp=0.d0
        dfs=0.d0
        sgtrw2=100.d0
        if(icl.eq.1) then
          inomde=3
        else if(icl.eq.2) then
          inomde=5
        else if(icl.eq.3) then
          inomde=2
        else if(icl.eq.4) then
          inomde=20
        else if(icl.eq.5) then
          itrsig=3
          el=1.d0
          inomde=2
        else if(icl.eq.6) then
          itrsig=3
          el=2.d0
          inomde=7
        else if(icl.le.9) then
          iselct=-1
          inomde=0
        else if(icl.eq.10) then
          inomde=3
          sgtrw2=2.d0
        else if(icl.eq.11) then
          itrsig=3
          el=0.d0
          inomde=1
        else if(icl.eq.12) then
          itrsig=4
          inomde=3
        else if(icl.eq.13) then
          itrsig=2
          inomde=1
        else if(icl.eq.14) then
          itrsig=3
          el=1.d0
          inomde=3
        else if(icl.le.21) then
c         itrsig = 1: sigma from sigp and dfsig (summary file unused)
          itrsig=1
          nsg=1
          sgp=1.d0
          dfs=0.5d0
          if(icl.eq.16) then
            nsg=2
            sgp=4.d0
          else if(icl.eq.17) then
            nsg=3
            sgp=4.d0
            dfs=0.25d0
          else if(icl.eq.18) then
            nsg=2
            sgp=-4.d0
          else if(icl.eq.19) then
            nsg=4
          else if(icl.eq.20) then
            sgp=99.d0
            dfs=5.d0
          else if(icl.eq.21) then
            itrsig=8
          end if
        else if(icl.eq.22) then
          itrsig=5
          el=0.d0
          inomde=2
        else if(icl.eq.23) then
c         iselct = -1 with the degree outside the el window
          iselct=-1
          eltrw1=3.d0
        else if(icl.eq.25) then
c         itrsig = 1 overwrites the saved sign (signew.n.d.f:97)
          itrsig=1
          nsg=1
          sgp=1.d0
          dfs=0.5d0
        else if(icl.eq.27) then
c         itrsig = 1 with sigma outside the window still saves it
          itrsig=1
          nsg=1
          sgp=99.d0
          dfs=5.d0
        else
c         calls 24, 26 and 28: summary-file mode 3 again (itrsig = 2,
c         iselct = 1), which returns the saved sign once n = ninit
          inomde=3
        end if
        cl(1)=itrsig
        cl(2)=nsg
        cl(3)=iselct
        cl(4)=inomde
        cl(5)=sgp
        cl(6)=dfs
        cl(7)=30
        cl(8)=el
        cl(9)=sgtrw1
        cl(10)=sgtrw2
        cl(11)=eltrw1
        cl(12)=eltrw2
        call orec(iout,'SCALL',cl,12)
        sgo(1)=signew(itrsig,nsg,iselct,inomde,sgp,dfs,30,el,icry)
        if(icry.ne.1) sgo(1)=0.d0
        sgo(2)=icry
        sgo(3)=el
        sgo(4)=iordtr
        call orec(iout,'SOUT',sgo,4)
        eltrw1=-1.d0
      end do
      close(30,status='delete')
c order: sequential calls so the saved irsor1 carries over
      irotsl=0
      em=0.d0
      iy2=8
      do io=1,22
        nno=41
        iaso=1
        if(io.eq.5.or.io.eq.6.or.io.eq.12) iaso=2
        els_=0.d0
        icwo=0
        irso=0
        mdo=5
        ipo=0
        if(io.eq.2) irso=5
        if(io.eq.3) then
          irso=5
          els_=1.d0
        end if
        if(io.eq.4) then
          irso=12
          els_=1.d0
        end if
        if(io.eq.5) irso=-12
        if(io.eq.6) irso=11
        if(io.eq.7) then
          irso=5
          els_=1.d0
          mdo=2
        end if
        if(io.eq.8) then
          irso=0
          mdo=2
          els_=1.d0
        end if
        if(io.eq.9) then
          irso=5
          icwo=1
          els_=1.d0
        end if
        if(io.eq.10) then
          irso=-13
          els_=2.d0
        end if
        if(io.eq.11) then
          irso=3
          els_=1.d0
          ipo=-1
        end if
        if(io.eq.12) then
          irso=-15
          els_=0.d0
        end if
        if(io.eq.21) then
          irso=8
          els_=1.d0
        end if
        if(io.eq.22) then
          irso=0
          els_=1.d0
          mdo=2
        end if
        if(io.ge.13.and.io.le.20) then
          irso=mod(io,3)*6-5
          els_=dble(mod(io,2))
          mdo=5
        end if
        do n=1,nno
          xo(n)=dble(n-1)/dble(nno-1)
          do jj=1,8
            yo(jj,n)=0.d0
          end do
        end do
        do n=1,nno
          fr=0.d0
          yo(1,n)=sin((3.d0+0.7d0*io)*xo(n)+0.3d0)
          yo(2,n)=cos((3.d0+0.7d0*io)*xo(n)+0.1d0)*xo(n)**2
          yo(3,n)=0.2d0*sin(5.d0*xo(n))
          yo(4,n)=0.d0
        end do
        yo(1,nno+1)=yo(1,nno)
        po(1)=els_
        po(2)=1.3d0
        po(3)=icwo
        po(4)=irso
        po(5)=nno
        po(6)=iaso
        po(7)=mdo
        po(8)=ipo
        po(9)=eprufl
        do ja=1,8
          data(ja)=0.d0
        end do
        data(7)=0.d0
        call orec(iout,'OX',xo,nno)
        call orec(iout,'OY',yo,8*42)
        call orec(iout,'OP',po,9)
        iordo=7
        eprufl_s=eprufl
        call order(xo,yo,data,aao,els_,po(2),icwo,irso,iy2,10,iordo,
     *    nno,iaso,mdo,ipo)
        po(1)=iordo
        call orec(iout,'OR',po,1)
      end do
c mchcff: matrices with finite, singular, signed-zero, Inf and NaN entries
      zero0=0.d0
      do mc=1,9
        do j=1,4
          do i=1,4
            dsm(i,j)=dble(1+mod(7*i+3*j,11))+0.01d0*dble(i*j)
          end do
        end do
        if(mc.eq.2) then
          do i=1,4
            dsm(i,2)=0.d0
          end do
        else if(mc.eq.3) then
          dsm(2,3)=-zero0
          dsm(4,1)=-zero0
        else if(mc.eq.4) then
          dsm(1,4)=1.d0/zero0
        else if(mc.eq.5) then
          dsm(3,2)=zero0/zero0
        else if(mc.eq.6) then
          do j=1,4
            do i=1,4
              dsm(i,j)=0.d0
            end do
          end do
        else if(mc.eq.7) then
          dsm(2,2)=1.d300
          dsm(3,3)=1.d300
          dsm(1,4)=-1.d300
        else if(mc.eq.8) then
          do j=1,4
            do i=1,4
              dsm(i,j)=dble(i)*dble(j)
            end do
          end do
        else if(mc.eq.9) then
          dsm(1,1)=-1.d-300
          dsm(2,2)=1.d-300
        end if
        do ms=1,4
          if(ms.eq.1) then
            is=1
            js=1
            isetsl=0
          else if(ms.eq.2) then
            is=2
            js=3
            isetsl=0
          else if(ms.eq.3) then
            is=4
            js=4
            isetsl=0
          else
            is=3
            js=2
            isetsl=1
          end if
          do i=1,4
            cmc(i)=0.37d0
          end do
          err=-7.d0
          dmi(1)=is
          dmi(2)=js
          dmi(3)=isetsl
          call orec(iout,'MIN',dsm,16)
          call orec(iout,'MCI',dmi,3)
          call mchcff(dsm,cmc,is,js,isetsl,err)
          dmo(1)=cmc(1)
          dmo(2)=cmc(2)
          dmo(3)=cmc(3)
          dmo(4)=cmc(4)
          dmo(5)=is
          dmo(6)=js
          dmo(7)=err
          call orec(iout,'MOUT',dmo,7)
        end do
      end do
      call stvcases(iout)
      close(iout)
      end

c stevft: mesh, model rows and controls vary per case
      subroutine stvcases(iout)
      implicit double precision(a-h,o-z)
      parameter(nmx=70)
      common/rhsdat/ el,ell,alb,els,el1,sig,anres,perfac,data(8),
     *  aa(10,nmx)
      common/cincnt/ xmnevn,xfit, fcnorm, eps, epssol, dsigmx, fsig,
     *  dsigre,icow,iturpr,iplneq,iriche,nnwwin, moddet, itmax, irsevn,
     *  nftmax,irsord,iekinr,itsord,imissl,imjssl,imstsl
      common/cstdio/ istdin, istdou, istdpr, istder
      dimension xs(nmx), stin(16), stout(4), hdr(8)
      logical radial, fulmod
      istdpr=0
      do icase=1,24
        nn=40+mod(icase,5)*5
        do n=1,nn
          xs(n)=dble(n-1)/dble(nn-1)
          aa(1,n)=1.d0+0.1d0*xs(n)
          aa(2,n)=0.5d0+2.d0*xs(n)*xs(n)
          aa(4,n)=1.5d0-xs(n)
        end do
        ell=2.d0+dble(mod(icase,3))
        sig=0.3d0+0.9d0*dble(mod(icase,4))
        xmnevn=0.05d0*dble(mod(icase,3))
        xfit=-1.d0
        if(mod(icase,2).eq.0) xfit=0.5d0
        irsevn=mod(icase,5)-1
        nibc=2
        if(mod(icase,3).eq.0) nibc=1
        iasn=1+mod(icase,2)
        nfit=5+mod(icase*7,nn-8)
        radial=(icase.eq.7.or.icase.eq.19)
        fulmod=(nibc.eq.2)
        nev1=3
        xfit1=0.d0
        stin(1)=nn
        stin(2)=nibc
        stin(3)=nfit
        stin(4)=iasn
        stin(5)=0
        if(radial) stin(5)=1
        stin(6)=0
        if(fulmod) stin(6)=1
        stin(7)=xmnevn
        stin(8)=xfit
        stin(9)=irsevn
        stin(10)=ell
        stin(11)=sig
        call orec(iout,'TX',xs,nn)
        call orec(iout,'TIN',stin,11)
        call orec(iout,'TAA',aa,10*nn)
        call stevft(xs,nn,nibc,nfit,iasn,radial,fulmod,nev1,xfit1)
        stout(1)=nev1
        stout(2)=nfit
        stout(3)=xfit1
        call orec(iout,'TOUT',stout,3)
      end do
c     extra stevft cases: nev1 = nfit with no evanescent point,
c     nfit reset for irsevn .ge. 2, nev1 near the surface, iasn = 3
      do jcase=1,6
        nn=60
        nibc=2
        nfit=15
        iasn=1
        radial=.false.
        fulmod=.true.
        xmnevn=0.d0
        xfit=0.5d0
        irsevn=0
        ak4=-2.d0
        if(jcase.eq.2) then
          nn=70
          nfit=10
          xmnevn=0.2d0
          irsevn=2
          ak4=3.d0
        else if(jcase.ge.3.and.jcase.le.4) then
          nn=36
          nfit=8
          iasn=jcase-1
          xmnevn=0.5d0
          xfit=-1.d0
          ak4=3.d0
        else if(jcase.eq.5) then
          nfit=10
          xfit=-1.d0
        else if(jcase.eq.6) then
          nn=70
          nibc=1
          nfit=10
          iasn=2
          fulmod=.false.
          xmnevn=0.2d0
          irsevn=3
          ak4=3.d0
        end if
        do n=1,nn
          xs(n)=dble(n-1)/dble(nn-1)
          aa(1,n)=1.d0
          aa(2,n)=0.5d0
          aa(4,n)=ak4
        end do
        ell=2.d0
        sig=1.d0
        nev1=3
        xfit1=0.d0
        stin(1)=nn
        stin(2)=nibc
        stin(3)=nfit
        stin(4)=iasn
        stin(5)=0
        stin(6)=0
        if(fulmod) stin(6)=1
        stin(7)=xmnevn
        stin(8)=xfit
        stin(9)=irsevn
        stin(10)=ell
        stin(11)=sig
        call orec(iout,'TX',xs,nn)
        call orec(iout,'TIN',stin,11)
        call orec(iout,'TAA',aa,10*nn)
        call stevft(xs,nn,nibc,nfit,iasn,radial,fulmod,nev1,xfit1)
        stout(1)=nev1
        stout(2)=nfit
        stout(3)=xfit1
        call orec(iout,'TOUT',stout,3)
      end do
      return
      end
