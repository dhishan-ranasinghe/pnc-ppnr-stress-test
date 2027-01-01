"""How much of the unemployment coefficient comes from one quarter, Q2 2020?

Run from pnc-ppnr-stress-test:   python src/check_2020.py
"""
from model import load_data, train

PNC_REPORTED = 2527 + 1549 - 2515      # PNC's own figures for Q2 2020, $ millions

data = load_data()
as_filed = train(data)
data.loc["2020Q2", "ppnr"] = PNC_REPORTED
as_reported = train(data)

for name, model in [("As filed", as_filed), ("As PNC reported", as_reported)]:
    print(f"{name}: unemployment {model.params['unemployment']:.1f}, p-value {model.pvalues['unemployment']:.3f}")