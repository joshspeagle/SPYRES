

## nrk and nrkm det rows

`nrksw` calls `nrk` and `nrkm` on `y'' = -ak y` with `y(0) = a1` and `y(xe) = cr` over 4 to 6 points, with the left boundary row scaled by `bsc` so the first inversion's `err` is not exactly 1 (otherwise `log10(err)` is 0 and the site at `nrk.d.f:258` / `nrkm.d.f:335` is invisible). Cases 1 to 16 run `nrk` and `nrkm`; cases 17 to 36 run `nrkm` as an initial-value problem (`km = 2`), which takes the `ka == ik` branch to label 234 without the final boundary. Records are `det`, the written entries of `ea(1:ii, 1:3)` (the rest of the `id = 4` leading dimension is uninitialised and not compared), and `y`. Replacing any of the three `libm_log10` sites in `nrk` or the four in `nrkm` by the crlibm `log10` fails a row.

Not covered: `nrkm` with more than one region or `ki > 0`, `ncfac = 1`, `irsdif = 1`, and the error exits (labels 400 to 410).
