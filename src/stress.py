"""Run the Fed's 2026 severely adverse scenario through the model.

Run from pnc-ppnr-stress-test:   python src/stress.py
"""
import pandas as pd

from macro import fed_file
from model import load_data, ppnr_path, train

START = "2025Q4"            # the last actual quarter before the scenario
FED_RESULT = 19.7           # $ billions, nine quarters: Fed 2026 stress test results, Table A.22


def main():
    data = load_data()
    last = data.loc[START, "ppnr"]

    history = fed_file("2026_Final_Historic_Domestic.csv")
    scenario = fed_file("2026_Final_Supervisory_Severely_Adverse_Domestic.csv")
    economy = pd.concat([history.loc[START:START], scenario.loc["2026Q1":"2028Q1"]])

    stressed = ppnr_path(train(data), last, economy)      # the same model and the same path as in the test
    print(economy.assign(ppnr=stressed).fillna(last).round(1).to_string())
    print("\nNine quarters, $ billions")
    print(f"Model            {stressed.sum() / 1000:.1f}")
    print(f"No change        {9 * last / 1000:.1f}")
    print(f"Federal Reserve  {FED_RESULT}")


if __name__ == "__main__":
    main()