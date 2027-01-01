"""Fit PNC's PPNR on the economy, using data up to Q4 2022 only.

Run from pnc-ppnr-stress-test:   python src/model.py
"""
import warnings

import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.tsa.stattools import adfuller, kpss

DRIVERS = ["rate_3m", "yield_10y", "unemployment"]
TRAIN_END = "2022Q4"        # the model never sees anything after this quarter

warnings.filterwarnings("ignore", message="The test statistic is outside")    # KPSS only reports 0.01 to 0.10


def load_data():
    """One row per quarter: PPNR next to the three economic series."""
    pnc = pd.read_csv("data/processed/pnc_quarterly.csv", index_col="quarter")
    macro = pd.read_csv("data/processed/macro_quarterly.csv", index_col="quarter")
    return pnc[["ppnr"]].join(macro)


def train(data):
    """Regress the change in PPNR on the changes in the economy, up to TRAIN_END."""
    changes = data.diff().iloc[1:].loc[:TRAIN_END]
    model = smf.ols("ppnr ~ rate_3m + yield_10y + unemployment", data=changes)
    return model.fit(cov_type="HAC", cov_kwds={"maxlags": 4})    # Newey-West errors, 4 lags = one year


def ppnr_path(model, start, economy):
    """Start from the last actual PPNR and add up the predicted changes, quarter by quarter."""
    return start + model.predict(economy.diff().iloc[1:]).cumsum()


def stationarity(table):
    """ADF assumes a series drifts, KPSS assumes it is steady. A small p-value rejects the assumption."""
    rows = {}
    for name in table.columns:
        rows[name] = {
            "ADF p": adfuller(table[name], result_object=True).pvalue,
            "KPSS p": kpss(table[name], nlags="auto", result_object=True).pvalue,
        }
    return pd.DataFrame(rows).T.round(3)


def main():
    data = load_data()
    history = data.loc[:TRAIN_END]
    print("Levels")
    print(stationarity(history).to_string())
    print("\nQuarterly changes")
    print(stationarity(history.diff().iloc[1:]).to_string())

    model = train(data)
    print("\nChange in PPNR ($ millions), explained by changes in the economy")
    print(pd.DataFrame({
        "coefficient": model.params.round(1),
        "robust std error": model.bse.round(1),
        "p-value": model.pvalues.round(3),
    }).to_string())
    print(f"R-squared {model.rsquared:.2f} on {int(model.nobs)} quarterly changes")


if __name__ == "__main__":
    main()