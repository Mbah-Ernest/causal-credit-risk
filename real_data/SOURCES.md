# Real Nigerian macroeconomic data, Jan 2015 to Dec 2023 (108 months)

These replace the hard-coded fallback series in `src/data_ingestion.py::build_macro_fallback()`.
The file and column names match what `load_nbs_cpi()`, `load_nbs_fuel()` and `load_cbn_mpr()` expect,
and the paths match `config/params.yaml` (`data/raw/nbs_cpi_monthly.csv`, `data/raw/nbs_fuel_price.csv`,
`data/raw/cbn_mpr.csv`).

Collected on 28 Nov 2026 in a Claude chat session.

## 1. `nbs_cpi_monthly.csv`: headline inflation (year-on-year %, All Items)

- **Columns:** `year, month, inflation_rate` (used by the pipeline), plus `food_inflation` and
  `core_inflation` (All items less farm produce and energy), which are extra and not used.
- **Origin:** the NBS CPI series as republished in the CBN "Inflation Rates" data export
  (cbn.gov.ng/rates/inflrates.asp, columns `tyear, tmonth, allItemsYearOn, ...`). The CBN page blocks
  automated access, so the file was taken from a public GitHub mirror of that export:
  https://github.com/Dannywhilz001/Nigerian-Inflation-Dashboard (`Inflation_Data_in_Excel.xlsx`).
- **Spot-checked against NBS / press figures, all exact:**

  | Month | Value |
  |---|---|
  | Jan 2016 | 9.62 |
  | Dec 2016 | 18.55 |
  | Dec 2022 | 21.34 |
  | Jan 2023 | 21.82 |
  | Jun 2023 | 22.79 |
  | Jul 2023 | 24.08 |
  | Nov 2023 | 28.20 |
  | Dec 2023 | 28.92 |


## 2. `cbn_mpr.csv`: Monetary Policy Rate (%), the rate in effect at month end

Compiled from CBN MPC decisions (cbn.gov.ng/MonetaryPolicy/decisions.asp) and contemporaneous news
reports. Change points:

| MPC meeting | New MPR |
|---|---|
| (since Nov 2014) | 13.00 |
| 23–24 Nov 2015 | 11.00 |
| 21–22 Mar 2016 | 12.00 |
| 25–26 Jul 2016 | 14.00 |
| 25–26 Mar 2019 | 13.50 |
| 28 May 2020 | 12.50 |
| 21–22 Sep 2020 | 11.50 |
| 23–24 May 2022 | 13.00 |
| 18–19 Jul 2022 | 14.00 |
| 26–27 Sep 2022 | 15.50 |
| 21–22 Nov 2022 | 16.50 |
| 23–24 Jan 2023 | 17.50 |
| 20–21 Mar 2023 | 18.00 |
| 23–24 May 2023 | 18.50 |
| 24–25 Jul 2023 | 18.75 (held to Dec 2023; next change Feb 2024 to 22.75) |

**Convention:** a month takes the rate in force at the end of that month.

## 3. `nbs_fuel_price.csv`: petrol (PMS) national average retail price, NGN per litre

- **Columns:** `year, month, pms_price, source`. The pipeline converts `pms_price` to FPI with the first
  month = 100.
- **Dec 2015 to Dec 2023:** NBS "Premium Motor Spirit (Petrol) Price Watch" national averages.
  - Read from the 12-month tables in the December reports (nigerianstat.gov.ng/download/ID):
    - 492 (Dec 2016)
    - 701 (Dec 2017)
    - 869 (Dec 2018)
    - 1045 (Dec 2019)
    - 1214 (Dec 2020)
    - 1241057 (Jul 2021)
  - From the 2021–2023 monthly reports' executive summaries (each gives the current month, the previous
    month, and the same month one year earlier):
    - 1241091, 1241114, 1241299, 1241340, 1241398, 1241441
    - plus the reports 1241315, 1241323, 1241352, 1241363, 1241383, 1241408 as summarised in search
      results.
  - **Note on the Dec 2017 report:** its 12-month table text came out shifted by two months. The
    alignment was corrected using four independent NBS figures (Jan 2017 148.7, Feb 2017 149.8,
    Aug 2017 144.4, Oct 2017 146.0). Nov 2017 (145.6) and Dec 2017 (171.8) come from the executive
    summary.
  - Where an executive summary and an appendix "Grand Total" row differ slightly (e.g. Dec 2023:
    671.86 vs 672.46), the executive-summary value is used.
- **Jan to Nov 2015:** NBS did not publish a PMS price watch for these months, so the official regulated
  pump price is used instead.
  - The price was N97 until 18 Jan 2015, then N87 (FG/PPPRA announcement, 18 Jan 2015).
  - Jan 2015 is a day-weighted value of 92.81; Feb to Nov 2015 are 87.00.
  - These rows have `source = regulated_pump_price_PPPRA`. They understate real retail prices during
    the 2015 scarcity episodes; the NBS figure for Dec 2015 is 119.6. The experiments start the macro panel in December 2015.

## Important caveat

Real macro series do **not** make the study "real-data". Borrowers and default labels are still
synthetic. The macro panel is real; everything at borrower level is simulated. Global Findex is **not**
used anywhere in the code, so either use it or remove the claim.
