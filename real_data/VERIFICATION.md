# Verification of the macro series against official sources

Done on 21 December 2026 in Claude Code, using the official NBS e-library and the CBN website.
Period checked: December 2015 to December 2023 (97 months, the months used by the experiments).
Result: **no discrepancy in any series. No CSV was changed.**

## Inflation (`nbs_cpi_monthly.csv`, `inflation_rate`)
- Source: the 97 NBS "CPI and Inflation Report" / "Consumer Price Index" monthly PDFs
  (https://nigerianstat.gov.ng/download/<ID>, IDs 340 ... 1241439; the list is in
  `verification/cpi_official_vs_csv.csv`, column `id`).
- The headline year-on-year figure was read from each report's text and diffed against the CSV.
  - 76 months: identical to two decimals.
  - 10 months (2016 reports, which state one decimal only): identical after rounding to one decimal.
  - 11 months: the automatic read failed. Each was checked by hand in the same report or in the next month's report
    (2019-04 = 11.37 and 2021-04 = 18.12 appear in the May reports as "the rate recorded in April"; 2016-01 states 9.6%).
- The CSV was copied earlier from a public GitHub mirror of the CBN export. Its values agree with the NBS originals.

## Fuel (`nbs_fuel_price.csv`, `pms_price`)
- Source: the NBS "Premium Motor Spirit (Petrol) Price Watch" monthly PDFs (IDs in `verification/pms_official_vs_csv_parsed.csv`).
- 74 months: the price stated in the report's executive summary equals the CSV (to 0.05 naira).
- Remaining months, checked by other statements in the official reports:
  - Dec 2015 to Dec 2016 (13 months): the AVERAGE row of the December 2016 report (ID 492) equals the CSV exactly.
  - Jan 2017 (148.7): stated in the January 2018 report. Oct 2017 (146): stated in the October 2018 report.
  - Mar, Apr, Jul, Aug, Sep 2017: stated as the year-earlier price in the 2018 reports of the same months and in the Oct 2017 report for Sep.
  - Jun 2021 (165.61): stated in the July 2021 report. Nov 2022 (202.48): stated in the November 2023 report.
    Dec 2022 (206.19): stated in the December 2022 and 2023 reports.
- Jan to Nov 2015 are not used (regulated prices, not survey prices).

## Monetary policy rate (`cbn_mpr.csv`, `mpr`)
- Source: CBN "Key Decisions of the Monetary Policy Committee" list,
  https://www.cbn.gov.ng/MonetaryPolicy/decisions.html (all meetings 2015 to 2023).
- The 14 changes since Nov 2015 (11.00, 12.00, 14.00, 13.50, 12.50, 11.50, 13.00, 14.00, 15.50, 16.50, 17.50, 18.00, 18.50, 18.75)
  match the dates in `SOURCES.md`. Rebuilding the monthly series from the decisions (rate in force at month end)
  gives 0 mismatches over the 97 months.

## Limits
- The text of the PDFs was read automatically. Mismatches would have been flagged; none occurred in the 86 + 74 automatic reads,
  and the rest were checked by hand as above.
- Scanned or image-only pages were not read; no month depended on one after the cross-checks.
