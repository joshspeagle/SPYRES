# dashboard-data

Data branch for the SPYRES progress dashboard (`#1179`, `DECISIONS #107`).

`history.tsv` holds one headline row per merge to `main`. The `record-history` job in `.github/workflows/dashboard.yml` appends the rows; the documentation build reads them from this branch. Pull requests never change this branch, and it shares no history with `main`.
