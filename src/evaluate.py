"""The test: does the model beat a simple forecast on the 15 quarters it never saw?

Run from pnc-ppnr-stress-test:   python src/evaluate.py
"""
import matplotlib.pyplot as plt
import pandas as pd

from model import DRIVERS, TRAIN_END, load_data, ppnr_path, train


def make_forecasts(data):
    """Stand at the end of 2022 and forecast every quarter after it, three ways."""
    last = data.loc[TRAIN_END, "ppnr"]
    economy = data.loc[TRAIN_END:, DRIVERS]           # the true rates and unemployment: a head start for the model

    forecasts = data.loc["2023Q1":, ["ppnr"]].rename(columns={"ppnr": "actual"})
    forecasts["model"] = ppnr_path(train(data), last, economy)
    forecasts["no_change"] = last                                             # simple forecast 1
    forecasts["average_2022"] = data.loc["2022Q1":"2022Q4", "ppnr"].mean()    # simple forecast 2
    return forecasts


def error_table(forecasts):
    """RMSE punishes big misses more. MAE is the average miss. Bias shows the direction."""
    rows = {}
    for name in forecasts.columns.drop("actual"):
        error = forecasts["actual"] - forecasts[name]
        rows[name] = {"RMSE": (error ** 2).mean() ** 0.5, "MAE": error.abs().mean(), "bias": error.mean()}
    return pd.DataFrame(rows).T.round(0)


def draw(data, forecasts):
    recent = data.loc["2018Q1":, "ppnr"]
    first_quarters = recent.index[::4]
    plt.figure(figsize=(9, 4.5))
    plt.plot(recent, color="black", linewidth=2, label="Actual")
    plt.plot(forecasts["model"], color="#257de0", linewidth=2, label="Model")
    plt.plot(forecasts["no_change"], color="gray", linestyle="--", label="No change since Q4 2022")
    plt.axvline(TRAIN_END, color="lightgray", linewidth=1)
    plt.title("PNC quarterly PPNR in $ millions, with forecasts made at the end of 2022", loc="left")
    plt.xticks(first_quarters, [quarter[:4] for quarter in first_quarters])
    plt.ylim(0)
    plt.grid(axis="y", color="whitesmoke")
    plt.legend(loc="lower left", frameon=False)
    plt.tight_layout()
    plt.savefig("reports/forecast_test.png", dpi=150)


def main():
    data = load_data()
    forecasts = make_forecasts(data)
    print(forecasts.round(0).to_string())
    print()
    print(error_table(forecasts).to_string())
    print("\nWithout Q4 2023 and Q2 2024, the two quarters with large one-off items")
    print(error_table(forecasts.drop(["2023Q4", "2024Q2"])).to_string())
    draw(data, forecasts)
    print("Saved reports/forecast_test.png")


if __name__ == "__main__":
    main()