"""Checks on the parts that can go wrong quietly. Run from pnc-ppnr-stress-test:   pytest -q"""
import pandas as pd
import pytest

from load import to_quarterly

from model import DRIVERS, load_data, ppnr_path, train

# Work these two out by hand first, then type them in.
MY_QUARTERS = [10, 15, 20, 25, 12]            # filed year to date: 10, 25, 45, 70 in 2022, then 12 in Q1 2023
MY_Q4_2023_PPNR = 1288.26         # from my Excel sheet, in $ millions


def test_year_to_date_becomes_quarters():
    filed = pd.DataFrame({"nii": [10, 25, 45, 70, 12]}, index=pd.period_range("2022Q1", "2023Q1", freq="Q"))
    assert list(to_quarterly(filed)["nii"]) == MY_QUARTERS


def test_q4_2023_matches_my_excel():
    quarterly = pd.read_csv("data/processed/pnc_quarterly.csv", index_col="quarter")
    assert quarterly.loc["2023Q4", "ppnr"] == pytest.approx(MY_Q4_2023_PPNR, abs=1)

def test_model_never_sees_the_test_quarters():
    """Replace everything after 2022 with nonsense. The coefficients must not move."""
    data = load_data()
    spoiled = data.copy()
    spoiled.loc["2023Q1":] = 999
    assert list(train(spoiled).params) == list(train(data).params)


def test_forecast_uses_the_models_own_coefficients():
    """Rebuild the first forecast quarter by hand from the fitted coefficients."""
    data = load_data()
    model = train(data)
    start = data.loc["2022Q4", "ppnr"]
    change = data.diff().loc["2023Q1"]
    by_hand = start + model.params["Intercept"] + sum(model.params[name] * change[name] for name in DRIVERS)
    path = ppnr_path(model, start, data.loc["2022Q4":, DRIVERS])
    assert path.loc["2023Q1"] == pytest.approx(by_hand)