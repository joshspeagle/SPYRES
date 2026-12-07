# SPDX-License-Identifier: GPL-3.0-or-later
"""Single source of truth for the SPYRES brand tokens, marks, and wordmarks.

``docs/design/brand.md`` documents the design locked on 2026-12-04. Running
``python scripts/docs/brand.py`` writes, into ``docs/assets/brand/`` and
``docs/design/brand.md``:

* ``mark-{full,mid,tiny}-{light,dark}.svg``: the shell-star cuts;
* ``mark-tile-{light,dark}.svg`` and ``favicon.svg``: rounded dark app tiles;
* ``wordmark-{light,dark}.svg``: the outlined ``spyres`` wordmark;
* ``lockup-{light,dark}.svg`` and ``lockup-large-{light,dark}.svg``: mark
  plus wordmark lockups on a shared optical alignment;
* ``tokens.css``: light and dark custom properties plus MkDocs Material vars;
* ``spyres.mplstyle``: matplotlib defaults aligned to the light figure ground;
* generated tables inside ``docs/design/brand.md`` between comment markers.

Pass ``--check`` in CI or tests to verify every generated artifact, font file,
WCAG contrast bound, and table without writing files or requiring MESA logs.
Pass ``--fetch-fonts`` once when refreshing self-hosted WOFF2 subsets and
licences from Google Fonts.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import math
import re
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.recordingPen import RecordingPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"
BRAND_DIR = DOCS_DIR / "assets" / "brand"
FONTS_DIR = BRAND_DIR / "fonts"
BRAND_MD = DOCS_DIR / "design" / "brand.md"
CSS_PATH = DOCS_DIR / "stylesheets" / "spyres.css"

OUTLINE_FONT_NAME = "Fraunces144pt-ExtraBold.ttf"
OUTLINE_FONT_SHA256 = (
    "099fbf17e2e1f62dd5e5d226ad6ee7e7e6bb233df4776025359692102d347782"
)

#: Google Fonts CSS/OFL settings used only by ``--fetch-fonts``.
GOOGLE_OFL_BASE = "https://raw.githubusercontent.com/google/fonts/main/ofl"
FONT_SUBSETS = ("latin", "latin-ext")
CHROME_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


@dataclass(frozen=True)
class ColorToken:
    """Semantic colour token with light/dark hex values and contrast target."""

    name: str
    role: str
    light: str
    dark: str
    read_against: str
    min_contrast: float


#: Semantic tokens (light ground #FAF8F5, dark ground #13141F).
TOKENS: tuple[ColorToken, ...] = (
    ColorToken("bg", "page", "#FAF8F5", "#13141F", "ink", 4.5),
    ColorToken("surface", "panels, code", "#F3EFE9", "#1C1D2C", "ink", 4.5),
    ColorToken("raised", "hover, selected", "#EAE4DB", "#262739", "ink", 4.5),
    ColorToken(
        "rule", "hairlines, mesh (decorative)", "#E4DDD3", "#2E3044", "bg", 1.0
    ),
    ColorToken(
        "ink",
        "text; the MESA reference in plots",
        "#1A1B2E",
        "#ECEAF2",
        "bg",
        4.5,
    ),
    ColorToken(
        "ink-2", "secondary text, axes", "#5A5C72", "#A3A5BD", "bg", 4.5
    ),
    ColorToken(
        "brand",
        "spyres itself: its runs, the mark's envelope",
        "#A24A0C",
        "#FF9A5C",
        "bg",
        4.5,
    ),
    ColorToken("link", "links, focus", "#8A3A0A", "#FFB27A", "bg", 4.5),
    ColorToken(
        "core",
        "hot cores, highlights (marks only)",
        "#C9651D",
        "#FFC46B",
        "bg",
        3.0,
    ),
    ColorToken(
        "cool",
        "hot stars, remnants (marks only)",
        "#3A5BA0",
        "#A9BEFF",
        "bg",
        3.0,
    ),
    ColorToken(
        "bar",
        "top bar and footer, both themes",
        "#13141F",
        "#0D0E17",
        "bar-text",
        4.5,
    ),
    ColorToken("bar-text", "text on the bar", "#ECEAF2", "#ECEAF2", "bar", 4.5),
    ColorToken(
        "tip", '"In plain words" notes', "#0E7C86", "#3FB6C0", "bg", 4.5
    ),
    ColorToken("warn", "warnings", "#9A6200", "#E8AE52", "bg", 4.5),
    ColorToken(
        "danger", "errors, divergences", "#B42318", "#F97066", "bg", 4.5
    ),
)

TOKEN_MAP: dict[str, ColorToken] = {tok.name: tok for tok in TOKENS}
FIGURE_GROUND = TOKEN_MAP["bg"].light


@dataclass(frozen=True)
class ColorRamp:
    """Five-stop data colour ramp in light and dark themes."""

    name: str
    role: str
    light: tuple[str, str, str, str, str]
    dark: tuple[str, str, str, str, str]


#: Temperature, categorical, and sequential data colour ramps.
RAMPS: tuple[ColorRamp, ...] = (
    ColorRamp(
        "teff",
        "surface temperature only, hot to cool",
        ("#3A5BA0", "#7A86B8", "#C9651D", "#B0391F", "#8E2A1F"),
        ("#A9BEFF", "#F3EEFF", "#FFC46B", "#FF9A5C", "#FF7A45"),
    ),
    ColorRamp(
        "cat",
        "categories, in this order",
        ("#A24A0C", "#3A5BA0", "#0E7C86", "#8F2E74", "#5E8A1C"),
        ("#FF9A5C", "#A9BEFF", "#3FB6C0", "#D98CC4", "#9CC46A"),
    ),
    ColorRamp(
        "seq",
        "sequential (abundance, depth)",
        ("#F6E6D6", "#EFC39A", "#D9894E", "#A24A0C", "#5E2A10"),
        ("#3A2418", "#6E3A1C", "#B55E28", "#F29A5A", "#FFD3A8"),
    ),
)

RAMP_MAP: dict[str, ColorRamp] = {r.name: r for r in RAMPS}


@dataclass(frozen=True)
class FontSpec:
    """Self-hosted font family specification."""

    key: str
    family: str
    css_stack: str
    weights: str
    query: str
    licence_dir: str


FONTS: dict[str, FontSpec] = {
    "display": FontSpec(
        "display",
        "Fraunces",
        "'Fraunces', Georgia, serif",
        "600..800",
        "Fraunces:opsz,wght@9..144,600..800",
        "fraunces",
    ),
    "body": FontSpec(
        "body",
        "Atkinson Hyperlegible Next",
        "'Atkinson Hyperlegible Next', system-ui, sans-serif",
        "400..700",
        "Atkinson+Hyperlegible+Next:wght@400..700",
        "atkinsonhyperlegiblenext",
    ),
    "mono": FontSpec(
        "mono",
        "Atkinson Hyperlegible Mono",
        "'Atkinson Hyperlegible Mono', ui-monospace, monospace",
        "400..600",
        "Atkinson+Hyperlegible+Mono:wght@400..600",
        "atkinsonhyperlegiblemono",
    ),
}

#: Type scale: (role, font key, weight, size_px_or_label, line_height).
TYPE_SCALE: tuple[tuple[str, str, int, float | str, float | str], ...] = (
    ("wordmark, home hero", "display", 800, "outlines", "1.0"),
    ("page titles", "display", 600, 34, 1.15),
    ("section headings", "display", 600, 22, 1.25),
    ("subsection headings", "body", 600, 17, 1.3),
    ("running text", "body", 400, 16.5, 1.6),
    ("code, numbers in tables", "mono", 400, 14, 1.5),
    ("captions", "body", 400, 14, 1.45),
    ("labels (upper case)", "body", 600, 12, 1.4),
)

#: Sizes in px and rem.
SIZES: tuple[tuple[str, str, str], ...] = (
    (
        "accent-rule",
        "3 px",
        "rules marking the current page, notes, explainers",
    ),
    ("focus", "2 px", "keyboard focus ring"),
    ("radius", "3 px", "maximum corner radius on controls, panels, and code"),
    (
        "figure-text",
        "12 px",
        "minimum figure label size at 390 px viewport width",
    ),
    ("figure-max", "36 rem", "maximum width of plot panels in prose columns"),
)


@dataclass(frozen=True)
class MarkCut:
    """Parameters for one optical size cut of the shell-star mark."""

    name: str
    used_at: str
    shells: int
    gb_beads: int
    wd_beads: int
    cx: float
    cy: float
    radius: float
    shell_ks: tuple[float, ...]
    bead_radius_px: float
    bead_scale: float
    gb_orbit_delta: float
    wd_step: float


CUTS: tuple[MarkCut, ...] = (
    MarkCut(
        name="full",
        used_at="48 px and up",
        shells=4,
        gb_beads=6,
        wd_beads=5,
        cx=44.0,
        cy=42.0,
        radius=27.0,
        shell_ks=(1.0, 0.74, 0.50, 0.27),
        bead_radius_px=36.0,
        bead_scale=1.0,
        gb_orbit_delta=0.0,
        wd_step=7.5,
    ),
    MarkCut(
        name="mid",
        used_at="24 to 47 px",
        shells=3,
        gb_beads=4,
        wd_beads=3,
        cx=45.0,
        cy=44.0,
        radius=30.0,
        shell_ks=(1.0, 0.64, 0.30),
        bead_radius_px=40.0,
        bead_scale=7.0 / 6.0,
        gb_orbit_delta=0.0,
        wd_step=10.0,
    ),
    MarkCut(
        name="tiny",
        used_at="below 24 px",
        shells=2,
        gb_beads=3,
        wd_beads=0,
        cx=44.0,
        cy=48.0,
        radius=33.0,
        shell_ks=(1.0, 0.50),
        bead_radius_px=43.0,
        bead_scale=8.0 / 6.0,
        gb_orbit_delta=0.0,
        wd_step=0.0,
    ),
)

# ---------------------------------------------------------------------------
# Embedded MESA 26.4.1 provenance data for runs/star/1M_pre_ms_to_wd
# ---------------------------------------------------------------------------

MESA_TRACK_PROVENANCE: dict[str, Any] = {
    "mesa_version": "26.4.1",
    "case": "star/1M_pre_ms_to_wd",
    "stages": {
        "LOGS_to_end_core_h_burn": {
            "rows": 31,
            "history_sha256_prefix": "7dcd6b5138515506",
        },
        "LOGS_to_end_core_he_burn": {
            "rows": 200,
            "history_sha256_prefix": "987dd56608609ae4",
        },
        "LOGS_to_end_agb": {
            "rows": 57,
            "history_sha256_prefix": "e741bbac726a2f48",
        },
        "LOGS_to_wd": {
            "rows": 44,
            "history_sha256_prefix": "b905e0e34b777cbf",
        },
    },
}

#: Sampled (log_Teff, log_L) points from MESA 26.4.1 star/1M_pre_ms_to_wd.
#: GB: LOGS_to_end_core_he_burn + LOGS_to_end_agb rows sorted by log_L.
#: WD: the cooling track of LOGS_to_wd, from the row of maximum log_Teff
#: (model 12470) to the last row (model 12558), N rows picked by
#: np.round(np.linspace(first, last, N)).
TRACK_SAMPLES: dict[str, tuple[tuple[float, float], ...]] = {
    "gb_3": (
        (3.663948, 1.592778),
        (3.535433, 3.022706),
        (3.487291, 3.396501),
    ),
    "gb_4": (
        (3.663948, 1.592778),
        (3.628557, 2.090611),
        (3.541868, 3.251226),
        (3.487291, 3.396501),
    ),
    "gb_6": (
        (3.663948, 1.592778),
        (3.636962, 1.931651),
        (3.600025, 2.331149),
        (3.514870, 3.203374),
        (3.487829, 3.392661),
        (3.487291, 3.396501),
    ),
    "gb_8": (
        (3.663948, 1.592778),
        (3.650160, 1.796705),
        (3.629374, 2.025309),
        (3.565205, 2.693456),
        (3.519483, 3.164952),
        (3.488712, 3.386143),
        (3.487830, 3.392676),
        (3.487291, 3.396501),
    ),
    "wd_3": (
        (4.920780, 2.109931),
        (4.855458, 1.289342),
        (4.411796, -1.011109),
    ),
    "wd_5": (
        (4.920780, 2.109931),
        (4.906726, 1.779847),
        (4.855458, 1.289342),
        (4.596871, -0.172656),
        (4.411796, -1.011109),
    ),
}


@dataclass(frozen=True)
class ZamsSample:
    """One near-ZAMS point from a stored MESA 26.4.1 reference history."""

    case: str
    logs: str
    model_number: int
    history_sha256_prefix: str
    mass: float
    log_teff: float
    log_l: float
    log_r: float


#: Zero-age main sequence across masses, drawn as the long stroke of `y`.
#: Each point is the first history row with ``|L_nuc/L - 1| <= 0.01``
#: (``10**(log_Lnuc - log_L)``), except ``make_zams_low_mass``, which takes its
#: last row: that run stops at its own ``Lnuc_div_L_zams_limit = 0.9``.
#: Every run has ``Zbase = 0.02`` apart from ``make_zams_low_mass``
#: (``0.014``), the only stored run below ``0.5 Msun``. The two binary rows
#: precede any mass transfer. Ordered by increasing mass.
ZAMS_SAMPLES: tuple[ZamsSample, ...] = (
    ZamsSample(
        "star/make_zams_low_mass",
        "LOGS",
        196,
        "c3f03c05feb87d3f",
        0.085,
        3.423361,
        -3.386235,
        -1.017186,
    ),
    ZamsSample(
        "binary/jdot_gr_check",
        "LOGS1",
        1,
        "5aa364744d8c6722",
        0.5,
        3.585852,
        -1.404177,
        -0.351140,
    ),
    ZamsSample(
        "binary/evolve_both_stars",
        "LOGS2",
        10,
        "6936531594dc3e74",
        0.8,
        3.682675,
        -0.602699,
        -0.144047,
    ),
    ZamsSample(
        "star/1M_pre_ms_to_wd",
        "LOGS_to_end_core_h_burn",
        170,
        "7dcd6b5138515506",
        1.0,
        3.748897,
        -0.152916,
        -0.051600,
    ),
    ZamsSample(
        "star/1.5M_with_diffusion",
        "LOGS",
        1,
        "fbd1f902a90d008e",
        1.5,
        3.848868,
        0.687490,
        0.168662,
    ),
    ZamsSample(
        "star/high_rot_darkening",
        "LOGS",
        6,
        "42146592dc1dda5e",
        3.0,
        4.044929,
        1.884192,
        0.374891,
    ),
    ZamsSample(
        "star/gyre_in_mesa_spb",
        "LOGS",
        20,
        "065361c8c08daa8a",
        5.0,
        4.231648,
        2.730123,
        0.424418,
    ),
    ZamsSample(
        "star/hot_cool_wind",
        "LOGS",
        10,
        "1a4599200945b962",
        7.0,
        4.318100,
        3.241541,
        0.507224,
    ),
    ZamsSample(
        "star/gyre_in_mesa_bcep",
        "LOGS",
        10,
        "59f1e31df943432c",
        12.0,
        4.443219,
        3.999430,
        0.635930,
    ),
    ZamsSample(
        "star/16M_conv_premix",
        "LOGS",
        210,
        "0035c1d665a6de81",
        16.0,
        4.496631,
        4.359379,
        0.709080,
    ),
    ZamsSample(
        "binary/wind_fed_bhhmxb",
        "LOGS1",
        30,
        "76a8879ce78e7fd1",
        19.957,
        4.539329,
        4.634521,
        0.761256,
    ),
)

#: The `y` junction is the turnoff: the ZAMS mass of the giant-branch run.
TURNOFF_MASS = 1.0

#: Polished optical kerning in font units (UPM = 2000) around `y` bead arms.
WORDMARK_TRACKING_EM = 0.004
WORDMARK_KERN_UNITS: dict[tuple[str, str], float] = {
    ("p", "y"): -20.0,
    ("y", "r"): 0.0,
}

#: `y` bead geometry: the junction and the inset of both arm tips as
#: fractions of the glyph width, how far the tail bends toward the horizontal,
#: and how far the last bead's centre sits above the glyph's descender.
Y_JUNCTION_X = 0.54
Y_ARM_INSET = 0.04
Y_TAIL_FLARE = 0.25
Y_TAIL_LIFT = 6.0

WORDMARK_COLORS: tuple[tuple[str, str], ...] = (
    ("#2A2440", "#E3D6EA"),  # s
    ("#6B2B30", "#F5C2B8"),  # p
    ("", ""),  # y (coloured per bead by log_Teff)
    ("#A2401A", "#FFB27A"),  # r
    ("#BE521C", "#FFC46B"),  # e
    ("#D06A22", "#FFD98A"),  # s
)


def _fmt(x: float) -> str:
    s = f"{x:.2f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _lum(hex_col: str) -> float:
    vals = [int(hex_col[i : i + 2], 16) / 255.0 for i in (1, 3, 5)]
    lin = [
        x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
        for x in vals
    ]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def wcag_contrast(a: str, b: str) -> float:
    """Return the WCAG 2.x contrast ratio of two hex colours."""
    hi, lo = sorted((_lum(a), _lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def teff_color(log_teff: float, *, dark: bool) -> str:
    """Interpolate the ``teff`` colour ramp for a given ``log_Teff``."""
    ramp = RAMP_MAP["teff"]
    palette = ramp.dark if dark else ramp.light
    # Stops run cool-to-hot (ascending log_Teff) for numpy interpolation.
    stops_t = np.array([3.55, 3.65, 3.76, 4.00, 4.60], dtype=float)
    ordered_hex = list(reversed(palette))
    rgb = []
    for ch in range(3):
        vals = [int(h[1 + 2 * ch : 3 + 2 * ch], 16) for h in ordered_hex]
        rgb.append(round(float(np.interp(log_teff, stops_t, vals))))
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def _log_radii(samples: tuple[tuple[float, float], ...]) -> list[float]:
    return [0.5 * lum - 2.0 * (t - 3.7617) for t, lum in samples]


def _shell_colors(dark: bool, nr: int, outer: str | None = None) -> list[str]:
    base = (
        ["#F5C2B8", "#FF9A5C", "#FFC46B", "#FFF4E2"]
        if dark
        else ["#6B2B30", "#C9651D", "#F2B27A", "#FFE3B8"]
    )
    if outer is not None:
        base[0] = outer
    if nr == 4:
        return base
    return [base[0], *base[1:][-(nr - 1) :]]


def _shell_circles(
    cx: float,
    cy: float,
    radius: float,
    ks: tuple[float, ...],
    cols: list[str],
) -> list[str]:
    return [
        f'<circle cx="{_fmt(cx)}" cy="{_fmt(cy)}" '
        f'r="{_fmt(radius * k)}" fill="{c}"/>'
        for k, c in zip(ks, cols, strict=True)
    ]


def _bezier_even(
    p0: tuple[float, float],
    k: tuple[float, float],
    p2: tuple[float, float],
    n: int,
) -> list[tuple[float, float]]:
    """Return ``n`` points evenly spaced by arc length on a quadratic Bezier."""
    ts = np.linspace(0.0, 1.0, 401)
    pts = np.array(
        [
            (1 - ts) ** 2 * a + 2 * ts * (1 - ts) * b + ts**2 * c
            for a, b, c in zip(p0, k, p2, strict=True)
        ]
    ).T
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    targets = np.linspace(0.0, float(s[-1]), n)
    return [
        (
            float(np.interp(t, s, pts[:, 0])),
            float(np.interp(t, s, pts[:, 1])),
        )
        for t in targets
    ]


#: Ends of the giant-branch path in the mark, each given as (angle in degrees,
#: distance in units of ``bead_radius_px``) from the star centre. The path
#: starts below the star's right shoulder and ends at the upper right, bending
#: like a subgiant branch turning into the red giant branch.
MARK_GB_START = (-50.0, 1.0)
MARK_GB_END = (32.0, 1.24)
#: First (hottest, brightest) white-dwarf bead in the mark, given like the
#: giant-branch ends, and the slope of the cooling track, which steps down and
#: to the right.
MARK_WD_START = (220.0, 1.0)
MARK_WD_SLOPE = 0.8


def _polar(cut: MarkCut, spec: tuple[float, float]) -> tuple[float, float]:
    ang = math.radians(spec[0])
    dist = spec[1] * cut.bead_radius_px
    return cut.cx + dist * math.cos(ang), cut.cy - dist * math.sin(ang)


def mark_beads(cut: MarkCut) -> list[tuple[float, float, float, float]]:
    """Return ``(cx, cy, radius, log_Teff)`` beads around the mark's star.

    The mark reads as a Hertzsprung-Russell diagram, with luminosity up and
    temperature falling to the right. The star is the main-sequence turnoff.
    Giant-branch beads climb from below its right shoulder to the upper right
    in order of rising ``log_L``; white-dwarf beads sit at the lower left and
    step down and to the right as the remnant cools and fades.
    """
    beads: list[tuple[float, float, float, float]] = []
    gb_pts = TRACK_SAMPLES[f"gb_{cut.gb_beads}"]
    p0 = _polar(cut, MARK_GB_START)
    p2 = _polar(cut, MARK_GB_END)
    path = _bezier_even(p0, (p2[0], p0[1]), p2, cut.gb_beads)
    for (bx, by), (lt, _), r_val in zip(
        path, gb_pts, _log_radii(gb_pts), strict=True
    ):
        rad = float(np.clip(2.6 + 1.3 * r_val, 2.0, 6.0)) * cut.bead_scale
        beads.append((bx, by, rad, lt))

    if cut.wd_beads > 0:
        wd_scale = 1.0 if cut.name == "full" else 1.4
        wx, wy = _polar(cut, MARK_WD_START)
        for k, (lt, _) in enumerate(TRACK_SAMPLES[f"wd_{cut.wd_beads}"]):
            bx = wx + k * cut.wd_step
            by = wy + k * cut.wd_step * MARK_WD_SLOPE
            beads.append((bx, by, (3.0 - 0.4 * k) * wd_scale, lt))
    return beads


def mark_body(
    cut: MarkCut,
    *,
    dark: bool,
    tile: bool = False,
    adaptive_tile: bool = False,
) -> list[str]:
    """Return SVG primitives in a ``100 x 100`` frame for a mark cut."""
    dk = dark or tile or adaptive_tile
    elems: list[str] = []
    if adaptive_tile:
        elems.append('<rect width="100" height="100" rx="22" class="tile-bg"/>')
    elif tile:
        bg_fill = TOKEN_MAP["bg"].dark if dark else TOKEN_MAP["ink"].light
        elems.append(
            f'<rect width="100" height="100" rx="22" fill="{bg_fill}"/>'
        )

    cols = _shell_colors(dk, cut.shells)
    elems.extend(_shell_circles(cut.cx, cut.cy, cut.radius, cut.shell_ks, cols))

    for bx, by, rad, lt in mark_beads(cut):
        elems.append(
            f'<circle cx="{_fmt(bx)}" cy="{_fmt(by)}" '
            f'r="{_fmt(rad)}" fill="{teff_color(lt, dark=dk)}"/>'
        )
    return elems


def mark_svg(cut: MarkCut, *, dark: bool, tile: bool = False) -> str:
    """Render a standalone mark SVG in a ``100 x 100`` frame."""
    body = "".join(mark_body(cut, dark=dark, tile=tile))
    label = f"spyres mark, {cut.name} cut"
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" '
        f'role="img" aria-label="{label}">{body}</svg>\n'
    )


def favicon_svg() -> str:
    """Render the tiny rounded tile favicon adapting to browser theme."""
    tiny = next(c for c in CUTS if c.name == "tiny")
    light_tile = TOKEN_MAP["ink"].light
    dark_tile = TOKEN_MAP["bg"].dark
    style = (
        f"<style>.tile-bg{{fill:{light_tile}}}"
        "@media (prefers-color-scheme:dark)"
        f"{{.tile-bg{{fill:{dark_tile}}}}}</style>"
    )
    body = style + "".join(mark_body(tiny, dark=False, adaptive_tile=True))
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        f"{body}</svg>\n"
    )


def _load_outline_font() -> tuple[TTFont, int, int]:
    font_path = FONTS_DIR / OUTLINE_FONT_NAME
    if not font_path.is_file():
        raise FileNotFoundError(
            f"Missing vendored wordmark font: {_rel(font_path)}"
        )
    digest = hashlib.sha256(font_path.read_bytes()).hexdigest()
    if digest != OUTLINE_FONT_SHA256:
        raise ValueError(
            f"{font_path.name} SHA-256 mismatch: {digest} != "
            f"{OUTLINE_FONT_SHA256}"
        )
    tt = TTFont(font_path)
    return tt, int(tt["OS/2"].sxHeight), int(tt["head"].unitsPerEm)


@dataclass(frozen=True)
class WordmarkMetrics:
    """Positions and bounding geometry for the outlined ``spyres`` wordmark."""

    total_width: float
    min_y: float
    max_y: float
    glyph_x_ranges: dict[str, tuple[float, float]]
    p_shell_right_x: float
    y_top_left_bead_left_x: float
    min_clearance_py: float
    min_clearance_yr: float


@functools.cache
def _cached_glyphs() -> tuple[
    int,
    int,
    dict[str, tuple[str, int, tuple[float, float, float, float]]],
    tuple[tuple[float, float], ...],
]:
    tt, xh, upm = _load_outline_font()
    gs = tt.getGlyphSet()
    cmap = tt.getBestCmap()
    hmtx = tt["hmtx"]
    glyphs: dict[str, tuple[str, int, tuple[float, float, float, float]]] = {}
    for ch in set("spyres"):
        gname = cmap[ord(ch)]
        svg_pen = SVGPathPen(gs)
        gs[gname].draw(svg_pen)
        bounds_pen = BoundsPen(gs)
        gs[gname].draw(bounds_pen)
        assert bounds_pen.bounds is not None
        x0, y0, x1, y1 = (float(v) for v in bounds_pen.bounds)
        glyphs[ch] = (
            svg_pen.getCommands(),
            int(hmtx[gname][0]),
            (x0, y0, x1, y1),
        )
    rec = RecordingPen()
    gs[cmap[ord("r")]].draw(rec)
    r_pts: list[tuple[float, float]] = []
    cur: tuple[float, float] = (0.0, 0.0)
    for cmd, args in rec.value:
        if cmd == "moveTo" and args:
            cur = (float(args[0][0]), float(args[0][1]))
            r_pts.append(cur)
        elif cmd == "lineTo" and args:
            end = (float(args[0][0]), float(args[0][1]))
            for step in range(1, 21):
                t = step / 20.0
                r_pts.append(
                    (
                        cur[0] * (1.0 - t) + end[0] * t,
                        cur[1] * (1.0 - t) + end[1] * t,
                    )
                )
            cur = end
        elif cmd in {"qCurveTo", "curveTo"} and args:
            for pt in args:
                if pt is not None:
                    r_pts.append((float(pt[0]), float(pt[1])))
                    cur = (float(pt[0]), float(pt[1]))
    return xh, upm, glyphs, tuple(r_pts)


def _y_bead_points(
    x0: float,
    w: float,
    top: float,
    desc: float,
) -> list[tuple[float, float, float, float]]:
    """Return ``(cx, cy, radius, log_Teff)`` beads forming ``y``.

    The ``y`` is a Hertzsprung-Russell diagram: luminosity up, temperature
    falling to the right. The long stroke is the zero-age main sequence
    (``ZAMS_SAMPLES``), hottest and most massive at the top left, coolest and
    least massive at the end of the tail. The junction is the turnoff of the
    ``1 Msun`` run, and the short arm is that run's giant branch climbing to
    the upper right.
    """
    top_l = (x0 + w * Y_ARM_INSET, top + 4.0)
    top_r = (x0 + w * (1.0 - Y_ARM_INSET), top + 4.0)
    end_y = desc - Y_TAIL_LIFT
    beads: list[tuple[float, float, float, float]] = []

    def bead(bx: float, by: float, lt: float, log_r: float) -> None:
        rad = float(np.clip(5.0 + 2.0 * log_r, 2.6, 10.5))
        beads.append((bx, by, rad, lt))

    # Main sequence: one bead per ZAMS sample, brightest first, evenly spaced
    # down the long stroke. The turnoff bead sets the junction.
    ms = sorted(ZAMS_SAMPLES, key=lambda s: -s.log_l)
    i_turn = next(i for i, s in enumerate(ms) if s.mass == TURNOFF_MASS)
    jy = top_l[1] + (end_y - top_l[1]) * i_turn / (len(ms) - 1)
    jx = x0 + w * Y_JUNCTION_X
    slope = (jx - top_l[0]) / (jy - top_l[1])
    for t, s in zip(np.linspace(0.0, 1.0, len(ms)), ms, strict=True):
        by = top_l[1] + (end_y - top_l[1]) * float(t)
        bx = top_l[0] + slope * (by - top_l[1])
        if by > jy:
            # Below the junction the tail bends toward the horizontal, as
            # the Fraunces descender does.
            tail = (by - jy) / (end_y - jy)
            bx += slope * (by - jy) * Y_TAIL_FLARE * tail
        bead(bx, by, s.log_teff, s.log_r)

    # Giant branch of the turnoff run, climbing the short arm.
    gb_pts = TRACK_SAMPLES["gb_8"]
    gb_r = _log_radii(gb_pts)
    gb_coords = np.linspace(0.0, 1.0, len(gb_pts))
    for t, (lt, _), rv in zip(gb_coords[1:], gb_pts[1:], gb_r[1:], strict=True):
        tf = float(t)
        bead(
            jx + (top_r[0] - jx) * tf,
            jy + (top_r[1] - jy) * tf,
            lt,
            rv,
        )
    return beads


def build_wordmark_elements(
    *,
    dark: bool,
    clip_id: str,
) -> tuple[list[str], WordmarkMetrics]:
    """Build SVG primitives and optical metrics for the ``spyres`` wordmark."""
    xh, upm, glyphs, r_contour_local = _cached_glyphs()
    sc = 100.0 / xh
    track = WORDMARK_TRACKING_EM * upm
    x = 0.0
    elems: list[str] = []
    x_ranges: dict[str, tuple[float, float]] = {}
    p_shell_right_x = 0.0
    p_ring_cx = 0.0
    p_ring_cy = 0.0
    p_ring_rs = 0.0
    y_left_bead_left = 0.0
    y_beads: list[tuple[float, float, float, float]] = []
    r_origin_x = 0.0
    min_y = 0.0
    max_y = 0.0

    word = "spyres"
    for i, (ch, (l_col, d_col)) in enumerate(
        zip(word, WORDMARK_COLORS, strict=True)
    ):
        if i > 0:
            x += WORDMARK_KERN_UNITS.get((word[i - 1], ch), 0.0)
        d, adv, (x0, y0, x1, y1) = glyphs[ch]
        col = d_col if dark else l_col
        tr = f"translate({_fmt(x * sc)} 0) scale({sc:.5f} {-sc:.5f})"

        key = f"{ch}{i}" if ch == "s" and i == 5 else ch
        x_ranges[key] = ((x + x0) * sc, (x + x1) * sc)
        min_y = min(min_y, -y1 * sc)
        max_y = max(max_y, -y0 * sc)

        if ch == "p":
            stem = (x1 - x0) * 0.30
            elems.append(
                f'<clipPath id="{clip_id}">'
                f'<rect x="{_fmt(x0 - 50)}" y="{_fmt(y0 - 50)}" '
                f'width="{_fmt(stem + 50)}" height="{_fmt(y1 - y0 + 100)}"/>'
                "</clipPath>"
            )
            elems.append(
                f'<path transform="{tr}" d="{d}" fill="{col}" '
                f'clip-path="url(#{clip_id})"/>'
            )
            ring_r = xh * 0.53
            p_ring_cx = (x + x1 - ring_r) * sc
            p_ring_cy = -xh * 0.5 * sc
            p_ring_rs = ring_r * sc
            elems.extend(
                _shell_circles(
                    p_ring_cx,
                    p_ring_cy,
                    p_ring_rs,
                    (1.0, 0.74, 0.50, 0.27),
                    _shell_colors(dark, 4, outer=col),
                )
            )
            p_shell_right_x = p_ring_cx + p_ring_rs
            min_y = min(min_y, p_ring_cy - p_ring_rs)
        elif ch == "y":
            y_beads = _y_bead_points(
                (x + x0) * sc, (x1 - x0) * sc, -100.0, -y0 * sc
            )
            for bx, by, rad, lt in y_beads:
                elems.append(
                    f'<circle cx="{_fmt(bx)}" cy="{_fmt(by)}" '
                    f'r="{_fmt(rad)}" fill="{teff_color(lt, dark=dark)}"/>'
                )
                min_y = min(min_y, by - rad)
                max_y = max(max_y, by + rad)
            ms0 = y_beads[0]
            y_left_bead_left = ms0[0] - ms0[2]
            x_ranges["y"] = (
                min(bx - r for bx, _, r, _ in y_beads),
                max(bx + r for bx, _, r, _ in y_beads),
            )
        else:
            if ch == "r":
                r_origin_x = x
            elems.append(f'<path transform="{tr}" d="{d}" fill="{col}"/>')
        x += adv + track

    min_clearance_py = min(
        math.hypot(bx - p_ring_cx, by - p_ring_cy) - (p_ring_rs + br)
        for bx, by, br, _ in y_beads
    )
    r_svg_pts = [
        ((r_origin_x + rx) * sc, -ry * sc) for rx, ry in r_contour_local
    ]
    min_clearance_yr = min(
        math.hypot(bx - rx, by - ry) - br
        for bx, by, br, _ in y_beads
        for rx, ry in r_svg_pts
    )

    metrics = WordmarkMetrics(
        total_width=x * sc,
        min_y=min_y,
        max_y=max_y,
        glyph_x_ranges=x_ranges,
        p_shell_right_x=p_shell_right_x,
        y_top_left_bead_left_x=y_left_bead_left,
        min_clearance_py=min_clearance_py,
        min_clearance_yr=min_clearance_yr,
    )
    return elems, metrics


def wordmark_svg(*, dark: bool) -> str:
    """Render the standalone outlined ``spyres`` wordmark SVG."""
    tag = "dark" if dark else "light"
    elems, metrics = build_wordmark_elements(
        dark=dark, clip_id=f"spyres-wm-{tag}-p"
    )
    pad_x = 12.0
    pad_y = 10.0
    vx = -pad_x
    vy = metrics.min_y - pad_y
    vw = metrics.total_width + 2.0 * pad_x
    vh = (metrics.max_y - metrics.min_y) + 2.0 * pad_y
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="{_fmt(vx)} {_fmt(vy)} {_fmt(vw)} {_fmt(vh)}" '
        'role="img" aria-label="spyres wordmark">'
        f"{''.join(elems)}</svg>\n"
    )


def lockup_svg(*, dark: bool, cut_name: str) -> str:
    """Render the mark beside the wordmark inside one standalone SVG."""
    cut = next(c for c in CUTS if c.name == cut_name)
    tag = "dark" if dark else "light"
    mark_elems = "".join(mark_body(cut, dark=dark))
    wm_elems, metrics = build_wordmark_elements(
        dark=dark, clip_id=f"spyres-lk-{cut_name}-{tag}-p"
    )
    # Match Brand.png proportion: x-height is 0.56 of the 100-unit mark box,
    # centered vertically against the 100-unit mark frame with 16-unit gap.
    wm_scale = 0.56
    gap = 16.0
    wm_top = metrics.min_y * wm_scale
    wm_bot = metrics.max_y * wm_scale
    wm_mid = 0.5 * (wm_top + wm_bot)
    wm_dy = 50.0 - wm_mid
    wm_group = (
        f'<g transform="translate({_fmt(100.0 + gap)} {_fmt(wm_dy)}) '
        f'scale({wm_scale:.4f})">{"".join(wm_elems)}</g>'
    )
    total_w = 100.0 + gap + metrics.total_width * wm_scale + 6.0
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {_fmt(total_w)} 100" '
        'role="img" aria-label="spyres">'
        f"{mark_elems}{wm_group}</svg>\n"
    )


def tokens_css() -> str:
    """Render CSS custom properties for light, dark, and MkDocs Material."""

    def theme_vars(dark: bool) -> str:
        lines = [
            f"  --s-{t.name}: {t.dark if dark else t.light};" for t in TOKENS
        ]
        for r in RAMPS:
            vals = r.dark if dark else r.light
            lines.extend(
                f"  --s-{r.name}-{i}: {c};" for i, c in enumerate(vals)
            )
        lines.extend(
            [
                "  --md-default-bg-color: var(--s-bg);",
                "  --md-default-fg-color: var(--s-ink);",
                "  --md-default-fg-color--light: var(--s-ink-2);",
                "  --md-default-fg-color--lighter: var(--s-ink-2);",
                "  --md-default-fg-color--lightest: var(--s-rule);",
                "  --md-primary-fg-color: var(--s-bar);",
                "  --md-primary-fg-color--dark: var(--s-bar);",
                "  --md-primary-bg-color: var(--s-bar-text);",
                "  --md-accent-fg-color: var(--s-link);",
                "  --md-typeset-color: var(--s-ink);",
                "  --md-typeset-a-color: var(--s-link);",
                "  --md-typeset-mark-color: var(--s-raised);",
                "  --md-typeset-table-color: var(--s-ink);",
                "  --md-typeset-table-color--light: var(--s-rule);",
                "  --md-code-bg-color: var(--s-surface);",
                "  --md-code-fg-color: var(--s-ink);",
                "  --md-admonition-bg-color: var(--s-surface);",
                "  --md-admonition-fg-color: var(--s-ink);",
                "  --md-footer-bg-color: var(--s-bar);",
                "  --md-footer-bg-color--dark: var(--s-bar);",
                "  --md-footer-fg-color: var(--s-bar-text);",
                "  --md-footer-fg-color--light: var(--s-ink-2);",
                "  --md-footer-fg-color--lighter: var(--s-rule);",
            ]
        )
        return "\n".join(lines)

    fixed = [f"  --s-font-{k}: {f.css_stack};" for k, f in FONTS.items()]
    type_css_keys = {
        "page titles": ("title", "display"),
        "section headings": ("section", "display"),
        "subsection headings": ("subsection", "body"),
        "running text": ("text", "body"),
        "code, numbers in tables": ("code", "mono"),
        "captions": ("caption", "body"),
        "labels (upper case)": ("label", "body"),
    }
    for role, _fkey, weight, size, lh in TYPE_SCALE:
        if role in type_css_keys and isinstance(size, (int, float)):
            tname, tfont = type_css_keys[role]
            fixed.append(
                f"  --s-type-{tname}: {weight} {_fmt(size)}px/{lh} "
                f"var(--s-font-{tfont});"
            )
    fixed.append("  --s-type-title-phone: 600 28px/1.15 var(--s-font-display);")
    fixed.extend(f"  --s-{name}: {val};" for name, val, _ in SIZES)
    fixed = [s.replace(" px", "px").replace(" rem", "rem") for s in fixed]
    fixed.extend(
        [
            f"  --s-figure-ground: {FIGURE_GROUND};",
            '  --md-text-font: "Atkinson Hyperlegible Next";',
            '  --md-code-font: "Atkinson Hyperlegible Mono";',
        ]
    )

    light_block = (
        theme_vars(False) + "\n" + "\n".join(fixed) + "\n  color-scheme: light;"
    )
    dark_block = theme_vars(True) + "\n  color-scheme: dark;"
    return (
        "/* Written by scripts/docs/brand.py; edit the tokens there. */\n"
        f':root,\n[data-md-color-scheme="default"] {{\n{light_block}\n}}\n'
        "@media (prefers-color-scheme: dark) {\n"
        '  :root:not([data-md-color-scheme="default"]) {\n'
        f"{dark_block}\n  }}\n}}\n"
        f'[data-md-color-scheme="slate"] {{\n{dark_block}\n}}\n'
    )


def matplotlib_style() -> str:
    """Render ``spyres.mplstyle`` aligned with light tokens."""
    # Matplotlib strips `#...` comments in `.mplstyle` files, so strip `#` here
    # just as in `axes.prop_cycle` above.
    cycle = ", ".join(f"'{c.lstrip('#')}'" for c in RAMP_MAP["cat"].light)
    lines = {
        "figure.dpi": "144",
        "figure.facecolor": TOKEN_MAP["bg"].light.lstrip("#"),
        "axes.facecolor": TOKEN_MAP["bg"].light.lstrip("#"),
        "savefig.facecolor": TOKEN_MAP["bg"].light.lstrip("#"),
        "axes.prop_cycle": f"cycler('color', [{cycle}])",
        "text.color": TOKEN_MAP["ink"].light.lstrip("#"),
        "axes.labelcolor": TOKEN_MAP["ink"].light.lstrip("#"),
        "axes.edgecolor": TOKEN_MAP["ink-2"].light.lstrip("#"),
        "xtick.color": TOKEN_MAP["ink-2"].light.lstrip("#"),
        "ytick.color": TOKEN_MAP["ink-2"].light.lstrip("#"),
        "grid.color": TOKEN_MAP["rule"].light.lstrip("#"),
        "axes.spines.top": "False",
        "axes.spines.right": "False",
        "legend.frameon": "False",
        "axes.formatter.useoffset": "False",
        "savefig.dpi": "300",
        "savefig.bbox": "tight",
    }
    header = "# Written by scripts/docs/brand.py; edit the tokens there.\n"
    return header + "".join(f"{k}: {v}\n" for k, v in lines.items())


def render_brand_tables() -> dict[str, str]:
    """Render generated Markdown tables keyed by HTML marker name."""
    cuts_rows = [
        "| Cut | Used at | Shells | Giant beads | WD beads | Files |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
        *[
            f"| `{c.name}` | {c.used_at} | {c.shells} | {c.gb_beads} | "
            f"{c.wd_beads} | `mark-{c.name}-{{light,dark}}.svg` |"
            for c in CUTS
        ],
    ]

    tok_rows = [
        "| Token | Role | Light | Contrast | Dark | Contrast | Read against |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | :--- |",
    ]
    for tok in TOKENS:
        ref = TOKEN_MAP[tok.read_against]
        cl = wcag_contrast(tok.light, ref.light)
        cd = wcag_contrast(tok.dark, ref.dark)
        tok_rows.append(
            f"| `{tok.name}` | {tok.role} | `{tok.light}` | {cl:.1f} | "
            f"`{tok.dark}` | {cd:.1f} | `{tok.read_against}` |"
        )

    ramp_rows = [
        "| Ramp | Role | Light stops | Dark stops |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for ramp in RAMPS:
        lc = " ".join(f"`{c}`" for c in ramp.light)
        dc = " ".join(f"`{c}`" for c in ramp.dark)
        ramp_rows.append(f"| `{ramp.name}-0..4` | {ramp.role} | {lc} | {dc} |")

    type_rows = [
        "| Role | Face | Weight | Size | Line height |",
        "| :--- | :--- | ---: | :--- | :--- |",
    ]
    for role, fkey, weight, size, lh in TYPE_SCALE:
        sz_str = f"{_fmt(size)} px" if isinstance(size, (int, float)) else size
        type_rows.append(
            f"| {role} | {FONTS[fkey].family} | {weight} | {sz_str} | {lh} |"
        )

    size_rows = [
        "| Size | Value | Use |",
        "| :--- | :--- | :--- |",
        *[f"| `{name}` | {val} | {use} |" for name, val, use in SIZES],
    ]

    return {
        "cuts": "\n".join(cuts_rows),
        "tokens": "\n".join(tok_rows),
        "ramps": "\n".join(ramp_rows),
        "type": "\n".join(type_rows),
        "sizes": "\n".join(size_rows),
    }


def update_brand_md(md_text: str) -> str:
    """Replace generated table blocks inside ``docs/design/brand.md``."""
    out = md_text
    for key, table in render_brand_tables().items():
        start = f"<!-- {key}:start -->"
        end = f"<!-- {key}:end -->"
        if start not in out or end not in out:
            raise ValueError(f"Missing marker pair {start}..{end} in brand.md")
        i = out.index(start) + len(start)
        j = out.index(end)
        out = out[:i] + "\n" + table + "\n" + out[j:]
    return out


def generated_outputs() -> dict[Path, str]:
    """Compute every deterministic generated text/SVG file by path."""
    out: dict[Path, str] = {
        BRAND_DIR / "favicon.svg": favicon_svg(),
        BRAND_DIR / "tokens.css": tokens_css(),
        BRAND_DIR / "spyres.mplstyle": matplotlib_style(),
    }
    for dark, tag in ((False, "light"), (True, "dark")):
        for cut in CUTS:
            out[BRAND_DIR / f"mark-{cut.name}-{tag}.svg"] = mark_svg(
                cut, dark=dark
            )
        tiny = next(c for c in CUTS if c.name == "tiny")
        out[BRAND_DIR / f"mark-tile-{tag}.svg"] = mark_svg(
            tiny, dark=dark, tile=True
        )
        out[BRAND_DIR / f"wordmark-{tag}.svg"] = wordmark_svg(dark=dark)
        out[BRAND_DIR / f"lockup-{tag}.svg"] = lockup_svg(
            dark=dark, cut_name="mid"
        )
        out[BRAND_DIR / f"lockup-large-{tag}.svg"] = lockup_svg(
            dark=dark, cut_name="full"
        )
    if BRAND_MD.is_file():
        out[BRAND_MD] = update_brand_md(BRAND_MD.read_text(encoding="utf-8"))
    return out


def check_contrasts() -> list[str]:
    """Verify every token meets its WCAG contrast requirement."""
    problems: list[str] = []
    for tok in TOKENS:
        ref = TOKEN_MAP[tok.read_against]
        for label, a, b in (
            ("light", tok.light, ref.light),
            ("dark", tok.dark, ref.dark),
        ):
            ratio = wcag_contrast(a, b)
            if ratio < tok.min_contrast:
                problems.append(
                    f"token {tok.name} ({label}) contrast {ratio:.2f} < "
                    f"{tok.min_contrast:.1f} vs {tok.read_against}"
                )
    return problems


def check_fonts() -> list[str]:
    """Verify self-hosted fonts, licences, outline TTF SHA, and fonts.css."""
    problems: list[str] = []
    outline_path = FONTS_DIR / OUTLINE_FONT_NAME
    if not outline_path.is_file():
        problems.append(f"missing {_rel(outline_path)}")
    else:
        digest = hashlib.sha256(outline_path.read_bytes()).hexdigest()
        if digest != OUTLINE_FONT_SHA256:
            problems.append(
                f"{OUTLINE_FONT_NAME} SHA-256 {digest} != {OUTLINE_FONT_SHA256}"
            )

    fonts_css_path = FONTS_DIR / "fonts.css"
    if not fonts_css_path.is_file():
        problems.append(f"missing {_rel(fonts_css_path)}")
        return problems
    css_text = fonts_css_path.read_text(encoding="utf-8")

    for spec in FONTS.values():
        slug = spec.family.replace(" ", "")
        for subset in FONT_SUBSETS:
            wf = FONTS_DIR / f"{slug}-{subset}.woff2"
            if not wf.is_file():
                problems.append(f"missing {_rel(wf)}")
        lic = FONTS_DIR / f"OFL-{spec.licence_dir}.txt"
        if not lic.is_file():
            problems.append(f"missing {_rel(lic)}")
        expected_w = spec.weights.replace("..", " ")
        found_w = re.findall(
            rf"font-family:\s*'{re.escape(spec.family)}';.*?"
            r"font-weight:\s*([\d ]+);",
            css_text,
            flags=re.DOTALL,
        )
        if found_w != [expected_w, expected_w]:
            problems.append(
                f"fonts.css weights for {spec.family}: "
                f"{found_w!r} != {[expected_w, expected_w]!r}"
            )
    return problems


def fetch_self_hosted_fonts() -> None:
    """Fetch WOFF2 subsets, SIL OFL texts, and write ``fonts.css``."""
    FONTS_DIR.mkdir(parents=True, exist_ok=True)

    def _get(url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": CHROME_UA})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return bytes(resp.read())

    faces: list[str] = []
    for spec in FONTS.values():
        css = _get(
            f"https://fonts.googleapis.com/css2?family={spec.query}&display=swap"
        ).decode("utf-8")
        blocks = dict(
            re.findall(
                r"/\*\s*([\w-]+)\s*\*/\s*(@font-face\s*\{.*?\})",
                css,
                flags=re.DOTALL,
            )
        )
        missing = set(FONT_SUBSETS) - set(blocks)
        if missing:
            raise RuntimeError(
                f"Missing font subsets {sorted(missing)} for {spec.family}"
            )
        slug = spec.family.replace(" ", "")
        for subset in FONT_SUBSETS:
            block = blocks[subset]
            m = re.search(r"url\((https://[^)]+\.woff2)\)", block)
            if m is None:
                raise RuntimeError(
                    f"No WOFF2 URL returned for {spec.family} ({subset})"
                )
            woff_name = f"{slug}-{subset}.woff2"
            (FONTS_DIR / woff_name).write_bytes(_get(m.group(1)))
            faces.append(
                re.sub(r"url\(https://[^)]+\)", f"url({woff_name})", block)
            )
        ofl_text = _get(f"{GOOGLE_OFL_BASE}/{spec.licence_dir}/OFL.txt").decode(
            "utf-8"
        )
        clean_ofl = "\n".join(line.rstrip() for line in ofl_text.splitlines())
        (FONTS_DIR / f"OFL-{spec.licence_dir}.txt").write_text(
            clean_ofl + "\n", encoding="utf-8"
        )

    header = (
        "/* Written by scripts/docs/brand.py --fetch-fonts; "
        "urls are relative to this file. */\n"
    )
    (FONTS_DIR / "fonts.css").write_text(
        header + "\n".join(faces) + "\n", encoding="utf-8"
    )


def check_all() -> list[str]:
    """Run all offline brand checks and return a list of failure messages."""
    issues: list[str] = []
    if not BRAND_MD.is_file():
        issues.append(f"missing {_rel(BRAND_MD)}")
    if not CSS_PATH.is_file():
        issues.append(f"missing {_rel(CSS_PATH)}")
    for path, expected in generated_outputs().items():
        if not path.is_file():
            issues.append(
                f"missing {_rel(path)} (run python scripts/docs/brand.py)"
            )
        elif path.read_text(encoding="utf-8") != expected:
            issues.append(
                f"{_rel(path)} is stale (run python scripts/docs/brand.py)"
            )
    issues.extend(check_contrasts())
    issues.extend(check_fonts())
    return issues


def write_all() -> list[Path]:
    """Generate and write all brand SVGs, CSS tokens, style, and tables."""
    written: list[Path] = []
    for path, content in generated_outputs().items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating or checking SPYRES brand assets."""
    parser = argparse.ArgumentParser(
        description="Generate or verify SPYRES brand assets and tokens."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify committed outputs, tables, and fonts without writing.",
    )
    parser.add_argument(
        "--fetch-fonts",
        action="store_true",
        help="Download self-hosted WOFF2 font subsets and SIL OFL licences.",
    )
    args = parser.parse_args(argv)
    if args.fetch_fonts:
        fetch_self_hosted_fonts()
        print(
            f"Fetched self-hosted fonts into {FONTS_DIR.relative_to(REPO_ROOT)}"
        )
        return 0
    if args.check:
        issues = check_all()
        if issues:
            for item in issues:
                print(item, file=sys.stderr)
            return 1
        print("brand.py --check: OK")
        return 0
    paths = write_all()
    print(f"Wrote {len(paths)} brand artifacts under docs/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
