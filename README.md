# Comparative Analysis of European Option Pricing

Black-Scholes assumes one constant volatility. Real markets do not: NIFTY options show a clear **volatility smile**. This project measures how much that assumption costs, and tests whether machine learning can correct the error on unseen data.

**Result:** on 346 unseen trading days and about 102,000 option prices, a ridge smile with a small boosted correction cut volatility error by **78%** against flat Black-Scholes, and by **19%** against the strongest simple baseline (95% block-bootstrap interval: **13% to 24%**).

![Test-period error](results/figures/model_comparison.png)

## Method

1. **Data.** 589 daily NSE F&O files, 8 July 2024 to 3 December 2026. NIFTY index options are European-style, so Black-Scholes is the right starting formula.
2. **Clean.** Liquid, out-of-the-money options with 5 to 90 days to expiry. The forward comes from put-call parity, so no dividend guess is needed.
3. **Convert** each price to an implied volatility by bisection.
4. **Model.** Fit on day *t*, price the options of day *t+1* given where the index is.
5. **Validate.** Tune before July 2025; test from July 2025 with monthly walk-forward refits.

| Model | What it does | Volatility error (points) | Price error (₹) |
|---|---|---:|---:|
| Flat Black-Scholes | One volatility for every option | 2.57 | 18.37 |
| Yesterday's volatility | Each option keeps its own | 0.80 | 7.87 |
| Ridge smile | Ridge regression on moneyness and maturity | 0.81 | 10.00 |
| Ridge + yesterday's error | Adds each option's last error | 0.71 | 8.64 |
| **+ boosting** | Learns how that error changes overnight | **0.57** | **6.96** |

Errors are mean absolute errors, averaged per day. A volatility point is 1 percentage point of annual volatility.

## Is the gain real?

Options on one day move together, so single options are not independent evidence. The interval resamples blocks of whole days. Treating every option as independent gives a falsely tight 18.9% to 19.6%.

![Bootstrap](results/figures/bootstrap.png)

| Check | Gain over best simple baseline | 95% interval |
|---|---:|---|
| Headline | 19.1% | 13.0% to 24.4% |
| Forward projected from the index (no next-day option price used) | 19.2% | 13.2% to 24.5% |
| March-April 2026 volatility spike removed | 15.0% | 8.1% to 22.2% |
| **BANKNIFTY**, same settings, no retuning | 17.0% | 3.6% to 29.1% |
| BANKNIFTY with the spike removed | 4.3% | -7.5% to 17.7% |

## Limits

- **Most of the boosting gain comes from one input, the day's index move.** Without it the gain is 1.9%.
- **Boosting is not proven better than a linear correction** with the same inputs: 5.9%, interval -1.6% to 12.1%.
- **On BANKNIFTY the gain depends on the volatility spike.** In calmer months it is not proven.
- It prices options *given* the index level. It does not forecast the index, and it is not a trading strategy: costs and bid-ask spreads are ignored.
- End-of-day prices are not perfectly synchronised across strikes.

The reasoning behind each choice is in [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                              # no data needed
python scripts/download_data.py     # NSE's public daily files
python scripts/tune.py              # development period only
python scripts/run_experiment.py    # writes results/
```

For the second index, add `--symbol BANKNIFTY --out results_banknifty` to the last command.

Raw NSE files are not included. The published results were computed from the original NSE zips as archived in [NSE-FNO-Data-bank](https://github.com/SantoshSrinivas79/NSE-FNO-Data-bank); its `data` folder also works: `--data path/to/NSE-FNO-Data-bank/data`.

## Layout

```
optpricing/pricing.py    Black-Scholes, binomial tree, implied volatility
optpricing/data.py       loading, filters, forward from put-call parity
optpricing/models.py     ridge smile and booster settings
optpricing/backtest.py   next-day pairs and walk-forward evaluation
optpricing/stats.py      block bootstrap
scripts/                 download, tune, run
tests/                   pricing identities and leakage tests
results/                 every NIFTY number quoted above
results_banknifty/       the second-index check
```
