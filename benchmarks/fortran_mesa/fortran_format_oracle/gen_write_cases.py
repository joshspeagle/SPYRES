"""Generate the whole-WRITE gfortran oracle and its Rust case table.

Writes gen_fortran_write_oracle.f90 (one WRITE per case, see its header) and
crates/spyres-utils/src/fortran_write_cases.rs (the same items as Rust
values), from the case lists below: F holds (format, items) for formatted
WRITEs, L the items of list-directed WRITEs. Items are Fortran expressions;
nanv and infv are a quiet NaN and +Infinity.

Usage: python gen_write_cases.py  (from this directory; then run rustfmt on
the .rs file and `make run-write`).
"""

import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
RS = (
    HERE.parents[2]
    / "crates"
    / "spyres-utils"
    / "src"
    / "fortran_write_cases.rs"
)

F = [
    ("(1x,3i5)", "1,2,3,4,5,6,7"),
    ("(i3,(2f8.3))", "1,1.5d0,2.25d0,-3.125d0,4d0,5d0"),
    ("(i3,2(1x,f6.2),a)", "7,1d0,2d0,'ab',3d0,4d0,'cd',5d0"),
    ("(i2,3(i3))", "1,2,3,4,5,6,7,8"),
    ("(/1x,i3/)", "1,2"),
    ("(//' x'/)", ""),
    ("(' hello')", ""),
    ("(i3:,', ')", "1"),
    ("(i3,', ',i3:,', ')", "1,2,3"),
    ("(1x,i3,' a',i3,' b')", "1"),
    ("(1x,i3,' a',i3,' b')", "1,2"),
    ("(5h1abcd,i3)", "4"),
    ("(1h+,28x,4hab,c)", ""),
    ("(1x,10(1h*),i3)", "9"),
    ("(///10x,60(1h*))", ""),
    ("(1pe12.4,(e12.4))", "1d0,2d0,3d0"),
    ("(1p2e13.5)", "1d0,-2d0,3d-7,4d10,5d0"),
    ("(i5,0pf12.7,1p2e13.5)", "3,0.5d0,1d0,2d0,4,0.25d0,3d0,4d0"),
    ("(1p,f8.3,e12.4)", "1.5d0,2.5d0"),
    ("(f8.3,e13.5,g12.4)", "-0d0,-0d0,-0d0"),
    ("(f8.3,f8.3,e13.5)", "-1d-9,-4d-4,-1d-300"),
    ("(f10.5,i4)", "-0d0,0"),
    ("(a40,'|')", "'short'"),
    ("(a3,'|')", "'longer text'"),
    ("(a,a,'|')", "'ab','cd'"),
    ("(1x,t10,i3,t2,i3)", "1,2"),
    ("(i3,tl2,i3,tr2,i3)", "1,2,3"),
    ("(2(i3,/))", "1,2,3"),
    ("(1x,2(i2,1x,f5.1),3x,a)", "1,2d0,3,4d0,'z',5,6d0"),
    ("(1x,i5,1p4e13.5)", "1,1d0,2d0,3d0,4d0,2,5d0,6d0,7d0,8d0"),
    ("(1x,a,(1x,1p5e12.4))", "'v:',1d0,2d0,3d0,4d0,5d0,6d0,7d0"),
    ("(1x,'n =',i7,'  x = ',1pe13.5)", "12,0.123d0"),
    ("(1x,f10.5,2l3)", "1d0,.true.,.false."),
    ("(sp,i4,f8.2,ss,i4)", "5,1d0,5"),
    ("(i3)", ""),
    ("(1x,'a',/,1x,'b',i3)", "1"),
    ("(e13.5)", "1d300"),
    ("(g13.5)", "0.1d0"),
    ("(1p,g13.5,0p,g13.5)", "123.456d0,1d-5"),
    ("(f8.0)", "2.5d0"),
    ("(es12.4,en12.3)", "12345.678d0,12345.678d0"),
    ("(i3,/,(i3,i3))", "1,2,3,4,5,6"),
    ("(1x,3(i2,:,','))", "1,2"),
    ("(1x,3(i2,:,','))", "1,2,3,4"),
    ("(z8,o8,b8)", "255,255,5"),
    ("(1x,'it''s',i2)", "1"),
    ("(1x,f6.2)", "1d0/0d0"),
    ("(i3,5x)", "1"),
    ("(i3,tr4)", "1"),
    ("(i3,t10)", "1"),
    ("(i3,t10,a)", "1,'z'"),
    ("(i3,5x,i3)", "1"),
    ("(1x,a,i3,2x)", "'q',4"),
    ("(1x,i3/1x,i3)", "1,2,3"),
    ("(3h ab,2x,1h',i2)", "5"),
    ("(1x,2hxy,(1x,i2,1h;))", "1,2,3"),
    ("(1x,1p3e10.2,(0p,f6.2))", "1d0,2d0,3d0,4d0,5d0"),
    ("(1x,e10.3,1p,e10.3,/,(e10.3))", "1d0,2d0,3d0"),
    ("(1x,f8.3)", "-0d0"),
    ("(1x,i4)", "-0"),
    ("(1x,g10.3)", "-1d-9"),
    ("(1x,d12.4)", "-0d0"),
    ("(f6.3,f6.3)", "-0.0004d0,0.0004d0"),
    ("(i5,i5)", "1,2,3"),
    ("(1x,'a'/)", ""),
    ("(t5,'x',t1,'y')", ""),
]
L = [
    "1",
    "-1",
    "0",
    "2147483647",
    "-2147483647",
    "1,2,3",
    "0d0",
    "-0d0",
    "1d0",
    "-1d0",
    "0.1d0",
    "1d-1",
    "0.09999999999999999d0",
    "1d-5",
    "1.5d-300",
    "1d16",
    "9.99999999999999d16",
    "1d17",
    "123456.789d0",
    "-123456.789d0",
    "1d300",
    "huge(1d0)",
    "tiny(1d0)",
    "5d-324",
    "1d0/3d0",
    "2d0/3d0",
    "0.5d0",
    "1d1",
    "1d2",
    "99999.5d0",
    "nanv",
    "-nanv",
    "infv",
    "-infv",
    "'abc'",
    "'abc','def'",
    "'abc',1",
    "1,'abc'",
    "'',1",
    "'a','',2",
    "1,2d0,'x',.true.",
    ".true.",
    ".false.,.true.",
    "1d0,'x','y',2",
    "1d0,2d0,3d0,4d0,5d0",
    "1,2,3,4,5,6,7,8,9,10",
    "'a long string of characters that goes past column eighty in one "
    "record ok', 1",
    "1d0,2d0,3d0,4d0,5d0,6d0,7d0,8d0",
    "-1d-300",
    "1d-310",
    "-1d0/3d0",
    "999999999999999.9d0",
    "0.099999999999999999d0",
    "1d17-1d0",
    "nanv,infv,'s',.false.",
]


def split_items(text: str) -> list[str]:
    """Split a Fortran item list at top-level commas."""
    out, cur, quote, depth = [], "", None, 0
    for ch in text:
        if quote:
            cur += ch
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
            continue
        cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def rust_value(e: str) -> str:
    """The FortranValue of one Fortran item expression."""
    if e.startswith("'"):
        body = e[1:-1].replace("''", "'").replace('"', '\\"')
        return f'Str("{body}")'
    if e in (".true.", ".false."):
        return f"Logical({'true' if e == '.true.' else 'false'})"
    if e in ("nanv", "-nanv"):
        return f"Real({'-' if e[0] == '-' else ''}f64::NAN)"
    if e in ("infv", "-infv"):
        return f"Real({'-' if e[0] == '-' else ''}f64::INFINITY)"
    if e == "huge(1d0)":
        return "Real(f64::MAX)"
    if e == "tiny(1d0)":
        return "Real(f64::MIN_POSITIVE)"
    if re.fullmatch(r"-?\d+", e):
        return f"Int({e})"
    r = re.sub(r"(\d)d([-+]?\d)", r"\1e\2", e)
    if "d" in r:
        raise ValueError(e)
    return f"Real({r})"


def rust_items(text: str) -> str:
    text = text.replace("1d0/0d0", "infv")
    vals = ", ".join(
        f"FortranValue::{rust_value(x)}" for x in split_items(text)
    )
    return f"|| vec![{vals}]"


def write_rust() -> None:
    out = [
        "// SPDX-License-Identifier: GPL-3.0-or-later",
        "// Generated by benchmarks/fortran_mesa/fortran_format_oracle/"
        "gen_write_cases.py:",
        "// the items of each WRITE of gen_fortran_write_oracle.f90.",
        "",
        "type Items = fn() -> Vec<FortranValue<'static>>;",
        "",
        "// Literals are copied from the Fortran source as written.",
        "#[allow(clippy::unreadable_literal, clippy::excessive_precision)]",
        f"const FORMATTED: [(&str, Items); {len(F)}] = [",
    ]
    for fmt, items in F:
        f = fmt.replace('"', '\\"')
        out.append(f'    ("{f}", {rust_items(items)}),')
    out += [
        "];",
        "",
        "#[allow(clippy::unreadable_literal, clippy::excessive_precision)]",
        f"const LIST: [Items; {len(L)}] = [",
    ]
    out += [f"    {rust_items(items)}," for items in L]
    out.append("];")
    RS.write_text("\n".join(out) + "\n")


HEADER = """\
! SPDX-License-Identifier: GPL-3.0-or-later
! Generated by gen_write_cases.py. gfortran output of whole WRITE statements
! as ADIPLS (adipls/adipack.c) and the MESA utils writers issue them: several
! items with format reversion, Hollerith and string edit descriptors, scale
! factors that persist across items, and list-directed output. Each case
! writes to a scratch file with one WRITE and prints
!   C <kind> <index> <number of records>
! then every record between '|' marks (kind F: formatted, L: list-directed).
program gen_fortran_write_oracle
   implicit none
   double precision :: nanv, infv, zero
   zero = 0d0
   nanv = transfer(int(z'7FF8000000000000', 8), 1d0)
   infv = 1d0/zero
"""

FOOTER = """\
contains
   subroutine dump(kind, idx)
      character, intent(in) :: kind
      integer, intent(in) :: idx
      character(len=1000) :: buf(50)
      integer :: n, ios, sz(50), k
      open(21, file='w.tmp', status='old', form='formatted')
      n = 0
      do
         read(21, '(a)', advance='no', size=sz(n+1), iostat=ios) buf(n+1)
         if (is_iostat_end(ios)) exit
         n = n + 1
      end do
      close(21)
      write(*, '(a,1x,a,1x,i0,1x,i0)') 'C', kind, idx, n
      do k = 1, n
         write(*, '(3a)') '|', buf(k)(1:sz(k)), '|'
      end do
   end subroutine dump
end program gen_fortran_write_oracle
"""


def write_fortran() -> None:
    body = []

    def emit(kind: str, idx: int, write: str) -> None:
        body.append(
            "   open(20, file='w.tmp', status='replace', form='formatted')"
        )
        body.append(f"   {write}")
        body.append("   close(20)")
        body.append(f"   call dump('{kind}', {idx})")

    for i, (fmt, items) in enumerate(F, 1):
        items = items.replace("1d0/0d0", "infv")
        fs = fmt.replace("'", "''")
        emit("F", i, f"write(20, '{fs}')" + (f" {items}" if items else ""))
    for i, items in enumerate(L, 1):
        emit("L", i, f"write(20, *) {items}")
    text = HEADER + "\n".join(body) + "\n" + FOOTER
    (HERE / "gen_fortran_write_oracle.f90").write_text(text)


if __name__ == "__main__":
    write_fortran()
    write_rust()
