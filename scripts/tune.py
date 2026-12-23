"""How the booster was chosen. Uses development data only (before 1 July 2025).

Each candidate is trained walk-forward and scored on January-June 2025.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optpricing import backtest as bt, data  # noqa: E402
from optpricing.models import BOOST_FEATURES, atm_vol, make_booster, make_linear  # noqa: E402

DEV_END, VALID_START = "2025-07-01", "2025-01-01"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "raw"))
    args = ap.parse_args()
    panel, _ = data.build_panel(data.load_raw(args.data))
    panel = panel[panel.date < DEV_END]

    rows = []
    for alpha in (0.01, 1, 10, 100):
        q = bt.make_pairs(panel, alpha)
        v = bt.daily_mae(q[q.date >= VALID_START], ["ridge", "carry"]).mean()
        rows.append({"candidate": f"ridge alpha={alpha}", "features": "-", "valid_mae": v["ridge"]})
        if alpha == 1:
            rows.append({"candidate": "carry (rule to beat)", "features": "-", "valid_mae": v["carry"]})

    q = bt.make_pairs(panel)
    atm = panel.groupby("date")[["m", "iv"]].apply(atm_vol)
    rv = panel.groupby("date").spot.first().pct_change().rolling(10).std()
    q["atm"], q["atm_chg_5d"] = q.prev_date.map(atm), q.prev_date.map(atm.diff(5))
    q["realised_vol"] = q.prev_date.map(rv)
    contract = ["m", "sqrt_T", "err_today"]
    sets = {"contract only": contract,
            "contract + market state": contract + ["atm", "atm_chg_5d", "realised_vol"],
            "contract + index move (chosen)": BOOST_FEATURES}
    sizes = {"small: 7 leaves, 100 trees": {}, "medium: 15 leaves, 200 trees": dict(max_leaf_nodes=15, max_iter=200),
             "large: 31 leaves, 400 trees": dict(max_leaf_nodes=31, max_iter=400)}
    for fname, feats in sets.items():
        for sname, kw in sizes.items():
            p = bt.walk_forward(q, VALID_START, features=feats, make_model=lambda: make_booster(**kw))
            rows.append({"candidate": sname, "features": fname, "valid_mae": bt.daily_mae(p, ["boost"]).boost.mean()})
    p = bt.walk_forward(q, VALID_START, make_model=make_linear)
    rows.append({"candidate": "linear", "features": "contract + index move (chosen)",
                 "valid_mae": bt.daily_mae(p, ["boost"]).boost.mean()})
    table = pd.DataFrame(rows).round(4)
    table.to_csv(ROOT / "results" / "tuning.csv", index=False)
    print(table.to_string())


if __name__ == "__main__":
    main()
