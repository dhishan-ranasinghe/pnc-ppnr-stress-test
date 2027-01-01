"""Quarterly averages of three economic series, checked against the Federal Reserve's own file.

Run from pnc-ppnr-stress-test:   python src/macro.py
"""
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/macro")
OUT = Path("data/processed")

# The same three series under the names each source uses.
FRED_NAMES = {"TB3MS": "rate_3m", "GS10": "yield_10y", "UNRATE": "unemployment"}
FED_NAMES = {
    "3-month Treasury rate": "rate_3m",
    "10-year Treasury yield": "yield_10y",
    "Unemployment rate": "unemployment",
}


def fred_quarterly():
    """Average the monthly values inside each quarter."""
    macro = pd.DataFrame()
    for fred_name, our_name in FRED_NAMES.items():
        monthly = pd.read_csv(RAW / f"{fred_name}.csv", index_col="observation_date", parse_dates=True)
        macro[our_name] = monthly[fred_name].groupby(monthly.index.to_period("Q")).mean()
    macro.index.name = "quarter"
    return macro.loc["2010Q1":"2026Q3"]


def fed_file(name):
    """Read one of the Fed's stress-test files and keep the same three series."""
    table = pd.read_csv(RAW / name)
    table.index = pd.PeriodIndex(table["Date"].str.replace(" ", ""), freq="Q")    # '2026 Q1' -> 2026Q1
    return table[list(FED_NAMES)].rename(columns=FED_NAMES)


def main():
    macro = fred_quarterly()
    fed = fed_file("2026_Final_Historic_Domestic.csv").loc["2010Q1":"2025Q4"]
    print("Largest gap between FRED and the Fed's file, in percentage points:")
    print((macro - fed).abs().max().round(2).to_string())
    macro.to_csv(OUT / "macro_quarterly.csv")
    print(f"Saved {len(macro)} quarters, {macro.index[0]} to {macro.index[-1]}")


if __name__ == "__main__":
    main()