# PNC PPNR stress test

Independent rebuild (2026) of a 2023 UC Irvine team project, from public data only. A personal project, not affiliated with PNC or the Federal Reserve. Forecasts and stress figures are model output.

**Question:** does a macro model of PNC's quarterly pre-provision net revenue (PPNR) beat a simple forecast on quarters it never saw?

**Answer:** No. Over the 15 quarters from Q1 2023 to Q3 2026, the model's typical error (RMSE) was $447 million. Assuming that PPNR stayed at its Q4 2022 level gave $367 million.

![PNC quarterly PPNR with two forecasts made at the end of 2022](reports/forecast_test.png)

| Forecast made at the end of 2022 | RMSE | MAE | Bias |
| --- | --- | --- | --- |
| Model | 447 | 346 | -122 |
| No change since Q4 2022 | 367 | 278 | -95 |
| 2022 average | 410 | 332 | 207 |

In $ millions. RMSE punishes big misses more, and MAE is the plain average miss. Bias is actual minus forecast, so a negative number means the forecast was too high. The rule was fixed before the test: the model wins only if its RMSE beats both simple forecasts.

## Why

The model learned from 2010 to 2022 that PPNR rises with interest rates. In 2023 rates rose again, but PNC's net interest income fell, from $3.68 billion in Q4 2022 to $3.40 billion in Q4 2023. Interest income grew by $1.39 billion, but interest expense grew by $1.67 billion, mostly because PNC paid more on deposits ([PNC's Q4 2023 supplement](https://www.sec.gov/Archives/edgar/data/713676/000071367624000006/q42023financialsupplement.htm)). So the model raised its forecast while funding costs were pushing PPNR down.

## One quarter decides the unemployment result

As filed, unemployment looks like the strongest driver. That result rests on one figure, PPNR for Q2 2020. The filing gives $1,127 million and PNC's own [Q2 2020 supplement](https://www.sec.gov/Archives/edgar/data/713676/000071367620000100/q22020financialsupplem.htm) gives $1,561 million. Three items explain $433 million of the $434 million gap. They are accounting, not the economy:

- PNC sold its BlackRock stake that quarter, and the half-year filing leaves BlackRock's income out ($181 million).
- The filing counts the provision for unused loan commitments as an expense ($212 million).
- The filing shows securities gains on a separate line ($40 million).

| PPNR for Q2 2020 | Unemployment coefficient | p-value |
| --- | --- | --- |
| 1,127, as filed | -58.9 | below 0.001 |
| 1,561, as PNC reported it | -4.3 | 0.607 |

So this data can't tell whether unemployment has an effect. The code is in `src/check_2020.py`.

## Stress check

Under the Federal Reserve's 2026 severely adverse scenario, the model gives $14.3 billion of PPNR over nine quarters, Q1 2026 to Q1 2028. "No change" gives $22.3 billion. The Fed's own result for PNC is $19.7 billion ([2026 results](https://www.federalreserve.gov/publications/files/2026-dfast-results-20260624.pdf), Table A.22). The Fed models 23 pieces of PPNR separately and adds operational-risk losses, so this is a rough comparison, not a validation.

## Second model: correlation matrix and Lasso

The 2023 team project chose its variables with a correlation matrix and Lasso. This rebuild uses both for a second model, chosen on data up to Q4 2022 only and then given the same test.

![Correlation of quarterly changes in the Fed's 28 variables](reports/correlation.png)

- **Correlation:** 13 of the 378 pairs are above 0.8, so one regression on all 28 variables could not tell them apart. The highest among my three drivers is 0.49.
- **Lasso:** it keeps 2 of the 28 variables: the unemployment rate and Japan's real GDP growth. The penalty comes from five checks in time order, never from a random split.
- **Stability:** without Q2 and Q3 2020, it keeps none.

| Forecast, Q1 2023 to Q4 2025 | RMSE | MAE | Bias |
| --- | --- | --- | --- |
| My three drivers | 462 | 345 | -240 |
| Lasso | 403 | 301 | -250 |
| No change since Q4 2022 | 378 | 284 | -182 |
| 2022 average | 352 | 275 | 119 |

This table has 12 quarters, not 15, because the Fed's history stops at Q4 2025.

**What it shows:** Letting the data choose the variables doesn't change the answer. Lasso does better than my three drivers (403 against 462), but it loses to both simple forecasts (378 and 352). Its choice also rests on two COVID quarters, so it isn't proof that unemployment or Japan's GDP drives PNC's revenue.

## Data

- **PNC:** FR Y-9C filings (RSSD ID 1069778), 67 quarters from Q1 2010 to Q3 2026, from the [FFIEC](https://www.ffiec.gov/npw/FinancialReport/FinancialDataDownload).
- **PPNR** = net interest income (BHCK4074) + noninterest income (BHCK4079) - noninterest expense (BHCK4093).
- **Year to date:** banks file these items cumulatively, so Q2, Q3 and Q4 subtract the quarter before.
- **Economy:** 3-month Treasury rate, 10-year Treasury yield and unemployment rate from FRED (TB3MS, GS10, UNRATE), checked against the [Federal Reserve's stress-test data](https://www.federalreserve.gov/supervisionreg/dfa-stress-tests-2026.htm).

## Method

1. ADF and KPSS tests show that the 3-month rate and unemployment drift, so the model uses quarterly changes.
2. Regress the change in PPNR on the changes in the three series, Q2 2010 to Q4 2022, with Newey-West standard errors.
3. From Q4 2022, add up the predicted changes for the next 15 quarters. The split is by time, never at random. The model is given the true rates and unemployment, so this tests the model. It is not a real-time forecast.
4. Compare the errors with two forecasts that need no model.

## Limits

- One bank and 51 quarterly changes, so every coefficient is uncertain. The 3-month rate passes the 5% level (p-value 0.032). The 10-year yield doesn't (0.086).
- One test period from one starting point. Another starting quarter could give another ranking.
- One-off events stay in the data: the BlackRock sale (May 2020), BBVA USA (June 2021), the FDIC special assessment (Q4 2023), the Visa share gain (Q2 2024) and FirstBank (January 2026). Without Q4 2023 and Q2 2024, the RMSE is $347 million for the model and $269 million for no change.
- A straight line can't show how deposit margins shrink when rates fall close to zero.

## Files

| File | What it does |
| --- | --- |
| `src/load.py` | Reads the 67 filings, turns year-to-date figures into quarters and works out PPNR |
| `src/macro.py` | Averages the FRED series by quarter and checks them against the Fed's file |
| `src/model.py` | Tests each series for drift, then fits the regression |
| `src/check_2020.py` | Fits it again with PNC's own figure for Q2 2020 |
| `src/evaluate.py` | Runs the 15-quarter test and draws the chart |
| `src/stress.py` | Runs the Fed's scenario through the model |
| `src/lasso.py` | Lets Lasso choose from the Fed's 28 variables, then runs the same test |
| `tests/test_ppnr.py` | Four checks: the year-to-date step, Q4 2023 against a hand calculation, no look-ahead, and the forecast against the fitted coefficients |

## Run it

The small files in `data/processed` are included, so the model, the test and the checks run without any download:

    python3.12 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python src/model.py && python src/check_2020.py && python src/evaluate.py && pytest -q

`src/load.py` and `src/macro.py` rebuild those files. They need the 67 filings in `data/raw/y9c`, and the FRED and Federal Reserve files in `data/raw/macro`. `src/stress.py` needs the two Federal Reserve files.

`src/lasso.py` needs the Fed's two history files, domestic and international.