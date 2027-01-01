"""Turn 67 FR Y-9C files into PNC's quarterly PPNR.

Run from pnc-ppnr-stress-test:   python src/load.py
"""
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/y9c")
OUT = Path("data/processed")
PNC = "1069778"             # PNC's ID in Federal Reserve data (its RSSD ID)
ITEMS = {"BHCK4074": "nii", "BHCK4079": "nonint_income", "BHCK4093": "nonint_expense"}

def pnc_row(path):
    """Open one quarter's file and keep only PNC's row."""
    table = pd.read_csv(path, sep="^", usecols=["RSSD9001", "RSSD9999", *ITEMS],
                        dtype=str, quoting=3, encoding="latin-1")
    row = table[table["RSSD9001"] == PNC]
    if len(row) != 1:
        raise SystemExit(f"{path.name}: expected one PNC row, found {len(row)}")
    return row

def to_quarterly(ytd):
    """Q1 stays as filed. Q2, Q3 and Q4 subtract the quarter before."""
    quarterly = ytd - ytd.shift(1)
    q1 = ytd.index.quarter == 1
    quarterly.loc[q1] = ytd.loc[q1]
    return quarterly

def main():
    ytd = pd.concat([pnc_row(path) for path in sorted(RAW.glob("BHCF*"))])
    ytd.index = pd.PeriodIndex(pd.to_datetime(ytd["RSSD9999"], format="%Y%m%d"), freq="Q", name="quarter")
    ytd = ytd[list(ITEMS)].rename(columns=ITEMS).astype(float) / 1000      # $ thousands to $ millions

    needed = pd.period_range("2010Q1", "2026Q3", freq="Q")
    if list(ytd.index) != list(needed):
        missing = [str(quarter) for quarter in needed if quarter not in ytd.index]
        raise SystemExit(f"Need 67 quarters, one file each. Found {len(ytd)}. Missing: {missing}")

    quarterly = to_quarterly(ytd)
    quarterly["ppnr"] = quarterly["nii"] + quarterly["nonint_income"] - quarterly["nonint_expense"]

    ytd.to_csv(OUT / "pnc_ytd.csv")
    quarterly.to_csv(OUT / "pnc_quarterly.csv")
    print("Year to date, as filed ($ millions)")
    print(ytd.tail(3).round(0).to_string())
    print("\nOne quarter at a time ($ millions)")
    print(quarterly.tail(3).round(0).to_string())
    print(f"\nSaved {len(quarterly)} quarters, {quarterly.index[0]} to {quarterly.index[-1]}")


if __name__ == "__main__":
    main()