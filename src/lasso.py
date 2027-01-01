"""A second model: Lasso chooses from the Fed's 28 variables, then takes the same test as the first model.

Run from pnc-ppnr-stress-test:   python src/lasso.py
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import error_table, make_forecasts
from model import TRAIN_END, load_data

US = "data/raw/macro/2026_Final_Historic_Domestic.csv"               # 16 variables
OTHERS = "data/raw/macro/2026_Final_Historic_International.csv"      # 12 variables
OUR_THREE = ["3-month Treasury rate", "10-year Treasury yield", "Unemployment rate"]
PENALTIES = range(10, 151, 10)                                       # 10, 20, 30 ... 150


def fed_changes():
    """Quarterly changes in the Fed's 28 variables. The Fed's history stops at Q4 2025."""
    us = pd.read_csv(US, index_col="Date").drop(columns="Scenario Name")
    others = pd.read_csv(OTHERS, index_col="Date").drop(columns="Scenario Name")
    levels = us.join(others)
    levels.index = levels.index.str.replace(" ", "")                 # "2010 Q1" becomes "2010Q1"
    levels = levels.loc["2010Q1":"2025Q4"]
    changes = levels.diff()
    for name in levels.columns:
        if "Level" in name or "exchange rate" in name:               # indexes and currencies: percent change
            changes[name] = levels[name].pct_change() * 100
    changes.columns = changes.columns.str.split(" (", regex=False).str[0]    # cut "(Level)" and the units
    return changes.iloc[1:]


def close_pairs(corr, limit=0.8):
    """Every pair of variables with a correlation above the limit, each pair once."""
    pairs = {}
    for i, first in enumerate(corr.columns):
        for second in corr.columns[i + 1:]:
            if abs(corr.loc[first, second]) > limit:
                pairs[f"{first} / {second}"] = corr.loc[first, second]
    return pd.Series(pairs).sort_values(ascending=False)


def draw(corr):
    plt.figure(figsize=(10, 9))
    plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)                 # red: move together, blue: move apart
    plt.xticks(range(len(corr)), corr.columns, rotation=90, fontsize=8)
    plt.yticks(range(len(corr)), corr.columns, fontsize=8)
    plt.colorbar(shrink=0.7)
    plt.title("Correlation of quarterly changes in the Fed's 28 variables, Q2 2010 to Q4 2022", loc="left", fontsize=11)
    plt.tight_layout()
    plt.savefig("reports/correlation.png", dpi=150)


def lasso_with(penalty):
    """Put every variable on the same scale, then fit Lasso with this penalty."""
    return make_pipeline(StandardScaler(), Lasso(alpha=penalty))


def kept(lasso, names):
    """The variables that Lasso did not set to zero."""
    coefficients = pd.Series(lasso[-1].coef_, index=names)
    return coefficients[coefficients != 0]


def try_penalties(x, y):
    """For each penalty: the error in five checks on later quarters, and how many variables stay in."""
    rows = {}
    for penalty in PENALTIES:
        lasso = lasso_with(penalty)
        scores = cross_val_score(lasso, x, y, cv=TimeSeriesSplit(5), scoring="neg_mean_squared_error")
        rows[penalty] = {"error": (-scores.mean()) ** 0.5, "kept": len(kept(lasso.fit(x, y), x.columns))}
    return pd.DataFrame(rows).T


def main():
    data = load_data()
    fed = fed_changes()
    x = fed.loc[:TRAIN_END]                                          # choose on the training quarters only
    y = data["ppnr"].diff().loc[x.index]

    corr = x.corr()
    draw(corr)
    pairs = close_pairs(corr)
    print(f"{len(pairs)} of 378 pairs have a correlation above 0.8. The five highest:")
    print(pairs.head().round(2).to_string())
    print("\nOur three drivers with each other")
    print(corr.loc[OUR_THREE, OUR_THREE].round(2).to_string())
    print("\nThe five variables closest to the change in PPNR")
    print(x.corrwith(y).sort_values(key=abs, ascending=False).head().round(2).to_string())

    table = try_penalties(x, y)
    best = table["error"].idxmin()
    lasso = lasso_with(best).fit(x, y)
    print("\nPenalties, tried on data up to Q4 2022")
    print(table.round(0).astype(int).to_string())
    print(f"Smallest error: penalty {best}. Lasso keeps")
    print(kept(lasso, x.columns).round(1).to_string())

    covid = ["2020Q2", "2020Q3"]
    table = try_penalties(x.drop(covid), y.drop(covid))
    print(f"Without Q2 and Q3 2020, Lasso keeps {table.loc[table['error'].idxmin(), 'kept']:.0f} variables")

    later = fed.loc["2023Q1":]
    changes = pd.Series(lasso.predict(later), index=later.index)
    forecasts = make_forecasts(data).loc[:"2025Q4"]
    forecasts["lasso"] = data.loc[TRAIN_END, "ppnr"] + changes.cumsum()
    print("\nThe same test, Q1 2023 to Q4 2025")
    print(error_table(forecasts).to_string())


if __name__ == "__main__":
    main()