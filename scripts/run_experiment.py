"""Run the whole study: python scripts/run_experiment.py --data data/raw"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optpricing import backtest as bt, data, plots, stats  # noqa: E402
from optpricing.models import BOOST_FEATURES, make_booster, make_linear  # noqa: E402

TEST_START = "2025-07-01"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--symbol", default="NIFTY", help="NIFTY, BANKNIFTY, ...")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    panel, log = data.build_panel(data.load_raw(args.data, args.symbol))
    pairs = bt.make_pairs(panel)
    pred = bt.add_prices(bt.walk_forward(pairs, TEST_START))
    vol, rupee = bt.daily_mae(pred), bt.daily_mae(pred, unit="price")

    # headline table
    table = pd.DataFrame({"vol_points_mae": vol.mean(), "rupee_mae": rupee.mean()})
    table["vs_flat_pct"] = 100 * (1 - table.vol_points_mae / table.vol_points_mae["flat"])
    table.round(3).to_csv(out / "model_comparison.csv")

    # significance
    main_ci = [stats.block_bootstrap(vol, "boost", w) for w in ("flat", "persist", "ridge", "carry")]
    price_ci = [stats.block_bootstrap(rupee, "boost", w) for w in ("flat", "persist", "ridge", "carry")]
    blocks = [stats.block_bootstrap(vol, "boost", "carry", block=b) for b in (1, 5, 10, 20, 40)]
    strip = lambda rows: pd.DataFrame([{k: v for k, v in r.items() if k != "samples"} for r in rows]).round(2)
    strip(main_ci).to_csv(out / "bootstrap_vol.csv", index=False)
    strip(price_ci).to_csv(out / "bootstrap_price.csv", index=False)
    strip(blocks).to_csv(out / "bootstrap_block_sensitivity.csv", index=False)
    naive = stats.row_bootstrap_naive(pred, "boost", "carry")

    # ablations: which part of the gain comes from the index move, and which from non-linearity?
    no_move = [f for f in BOOST_FEATURES if f != "index_move"]
    abl = pred[["date", "iv", "carry", "boost"]].copy()
    abl["boost_no_move"] = bt.walk_forward(pairs, TEST_START, features=no_move)["boost"]
    abl["linear"] = bt.walk_forward(pairs, TEST_START, make_model=make_linear)["boost"]
    abl_daily = bt.daily_mae(abl, ["carry", "linear", "boost_no_move", "boost"])
    rows = [stats.block_bootstrap(abl_daily, m, "carry") for m in ("linear", "boost_no_move", "boost")]
    rows.append(stats.block_bootstrap(abl_daily, "boost", "linear"))
    ablation = strip(rows)
    ablation.insert(2, "mae_better", [round(abl_daily[r["better"]].mean(), 3) for r in rows])
    ablation.to_csv(out / "ablation.csv", index=False)

    # robustness: forward projected from the index, so no day t+1 option price is an input
    strict = bt.daily_mae(bt.walk_forward(bt.make_pairs(panel, strict=True), TEST_START))
    strict_ci = strip([stats.block_bootstrap(strict, "boost", w) for w in ("flat", "persist", "ridge", "carry")])
    strict_ci.insert(2, "mae_better", round(strict.boost.mean(), 3))
    strict_ci.to_csv(out / "robustness_strict_forward.csv", index=False)

    # robustness: drop the March-April 2026 volatility spike, where errors were largest
    calm = vol[~vol.index.to_period("M").astype(str).isin(["2026-03", "2026-04"])]
    calm_ci = strip([stats.block_bootstrap(calm, "boost", w) for w in ("flat", "persist", "ridge", "carry")])
    calm_ci.insert(2, "mae_better", round(calm.boost.mean(), 3))
    calm_ci.to_csv(out / "robustness_without_spike.csv", index=False)

    # where the errors live
    side = pd.cut(pred.m, [-0.61, -0.3, -0.1, 0.1, 0.3, 0.61],
                  labels=["far puts", "near puts", "at the money", "near calls", "far calls"])
    mat = pd.cut(pred.days, [0, 14, 35, 90], labels=["5-14 days", "15-35 days", "36-90 days"])
    seg = []
    for kind, g in (("moneyness", side), ("maturity", mat)):
        for lab in g.cat.categories:
            sub = pred[g == lab]
            seg.append({"kind": kind, "segment": lab, "rows": len(sub), **bt.daily_mae(sub).mean().round(3)})
    segments = pd.DataFrame(seg)
    segments.to_csv(out / "segments.csv", index=False)
    vol.groupby(vol.index.to_period("M")).mean().round(3).to_csv(out / "monthly_mae.csv")

    # how much of what is left is one shift shared by every option that day?
    decomp = {}
    for m in ("carry", "boost"):
        e = 100 * (pred.iv - pred[m])
        shift = e.groupby(pred.date).mean()
        decomp[m] = {"shared_shift_share": float((shift**2).mean() / (e**2).groupby(pred.date).mean().mean()),
                     "corr_with_index_move": float(np.corrcoef(shift, pred.groupby("date").index_move.first())[0, 1])}

    # feature importance: extra error when one column is shuffled in the test period
    cut = pairs[pairs.date < TEST_START]
    model = make_booster().fit(cut[BOOST_FEATURES], cut.iv - cut.carry)
    hold = pairs[pairs.date >= TEST_START]
    y = hold.iv - hold.carry
    base = (y - model.predict(hold[BOOST_FEATURES])).abs().mean() * 100
    rng, imp = np.random.default_rng(0), {}
    day_move = hold.groupby("date").index_move.first()
    for f in BOOST_FEATURES:
        x = hold[BOOST_FEATURES].copy()
        if f == "index_move":       # constant within a day, so shuffle whole days
            x[f] = hold.date.map(pd.Series(rng.permutation(day_move.values), day_move.index)).values
        else:
            x[f] = rng.permutation(x[f].values)
        imp[f] = float((y - model.predict(x)).abs().mean() * 100 - base)

    summary = {
        "data": {"trading_days": int(panel.date.nunique()), "first": str(panel.date.min().date()),
                 "last": str(panel.date.max().date()), "filter_log": {k: int(v) for k, v in log.items()},
                 "pairs": len(pairs), "matched_share": len(pairs) / len(panel)},
        "test": {"start": TEST_START, "days": int(len(vol)), "options": int(len(pred)),
                 "options_per_day": len(pred) / len(vol)},
        "naive_row_bootstrap_vs_carry": naive, "remaining_error": decomp, "importance_vol_points": imp,
        "leak_check_max_train_end_before_prediction": bool((pred.train_end <= pred.prev_date).all()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    figs = out / "figures"
    plots.smile(panel, figs / "smile.png", args.symbol)
    plots.model_bars(table, figs / "model_comparison.png")
    plots.over_time(vol, figs / "error_over_time.png")
    plots.by_moneyness(pred, figs / "error_by_moneyness.png")
    plots.bootstrap(main_ci[-1], naive, figs / "bootstrap.png")
    plots.convergence(figs / "binomial_convergence.png")

    print(table.round(3), "\n\n", strip(main_ci), "\n\n", strip(price_ci), "\n\n", strip(blocks), "\n\n",
          ablation.to_string(), "\n\nSTRICT\n", strict_ci.to_string(), "\n\nWITHOUT SPIKE\n", calm_ci.to_string(), "\n\n", segments, "\n\n", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
