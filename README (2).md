# Data (not redistributed)

The raw data are not included because they belong to third parties. To rebuild the results, place them here:

| Path | Source | How to get it |
|---|---|---|
| `data/ngw/*.xls` | Nigeria Watch database, IFRA-Nigeria, University of Ibadan (http://www.nigeriawatch.org) | Register, then export all fatal incidents one calendar year at a time ("Full" export, English). Some browser downloads are saved HTML pages; the loader skips them. |
| `data/nga_admin2.geojson` | OCHA Common Operational Dataset, Nigeria subnational administrative boundaries, level 2 (774 LGAs) | https://data.humdata.org/dataset/cod-ab-nga |

## Exports used in the paper

| Export ID | Period |
|---|---|
| 2299 | 2013 |
| 1014 | 2013 to 2014 (overlap removed by incident ID) |
| 8307 | 2015 |
| 7448 | 2016 |
| 8209 | 2017 |
| 4181 | 2018 |
| 4213 | 2019 |
| 5420 | 2020 |
| 6436 | 2021 |
| 9320 | 2022 |
| 3404 | 2023 |
| 1622 | 2024 |
| 7755 | 2025 |
| 4678 | 1 January to 1 December 2026 (analysis stops at 30 November 2026) |

Duplicate incident IDs across exports are removed automatically.

## What is included here
`banditry_incident_ids.csv` lists the Nigeria Watch identifier, month and OCHA LGA code (`adm2_pcode`) of each of the
2,916 fatal banditry incidents analysed, so that the dataset can be checked against a fresh export.
