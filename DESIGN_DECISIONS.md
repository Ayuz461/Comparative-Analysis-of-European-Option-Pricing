# Design decisions

Each entry gives the choice, the alternative, and the evidence. Numbers come from `results/`.

**1. NIFTY index options, not US stocks.** US stock options are American-style and can be exercised early, so European Black-Scholes does not strictly apply. NIFTY options are European-style.

**2. Predict volatility, not price.** Prices range from a few rupees to hundreds mainly because of strike and maturity. Volatility puts every option on one scale, and Black-Scholes converts it back to a price exactly.

**3. Take the forward from put-call parity.** `F = K + exp(rT)(C - P)`, using the median of the five strikes nearest the money. This avoids guessing dividends. The 6.5% rate is then only used for discounting over at most 90 days.

**4. Keep liquid, out-of-the-money options.** At least 100 contracts traded, price of at least ₹2, and 5 to 90 days left. In-the-money options are mostly intrinsic value, so a small price error becomes a large volatility error.

**5. Moneyness is `ln(K/F) / sqrt(T)`.** A 3% distance is far for a one-week option and near for a three-month one. Dividing by `sqrt(T)` makes maturities comparable.

**6. Ridge with four inputs, refit daily.** `m`, `m²`, `sqrt(T)` and `m·sqrt(T)`: a parabola whose tilt changes with maturity. It explains a median 97% of a day's variation. The penalty hardly matters (development error is 1.007 for alpha 0.01 and 1), because about 320 options support four coefficients. It is there for stability.

**7. Choose a baseline that is hard to beat.** Beating flat Black-Scholes is easy. The real test is ridge plus each option's error from yesterday, a rule with no training.

**8. Boost the residual.** Boosting only learns what theory and the simple rule miss. With little data it falls back to a sensible answer.

**9. Keep the booster small.** The first version used market-level inputs and lost to the simple rule. There are thousands of rows but only about 120 days in the first training window, and market-level inputs take one value per day, so they were memorised.

| Development-period error | Small | Medium | Large |
|---|---:|---:|---:|
| Contract inputs only | 0.779 | 0.781 | 0.794 |
| + market state | 0.805 | 0.829 | 0.856 |
| **+ index move (chosen)** | **0.730** | 0.773 | 0.840 |

The rule to beat scored 0.807.

**10. Use the day's index move as an input.** Volatility usually rises when the index falls. At pricing time the index level is known, so this is not leakage, but it does define the task as pricing and not forecasting. It supplies most of the gain, so the result without it (1.9%) is reported too.

**11. Absolute error for both training and scoring.** Closing prices contain stale outliers, which squared error would overweight.

**12. Split by time and refit monthly.** A random split would put options from one day in both train and test. Development ends June 2025 and testing starts July 2025.

**13. Bootstrap whole days in blocks of 10.** Same-day options share one shock, and volatile spells last. The interval stays above zero for every block length from 1 to 40 days.

**14. Check the forward for leakage.** The next-day forward uses next-day call-minus-put prices. That difference contains no volatility, but a strict version that projects the forward from the index removes the doubt. The gain is unchanged (19.2%).

**15. Repeat on a second index without retuning.** BANKNIFTY gives a 17.0% gain (3.6% to 29.1%) with settings chosen only on NIFTY. The two indices share dates and shocks, so this is supporting evidence and not a fully independent test. With the March-April 2026 spike removed, the BANKNIFTY gain is 4.3% and its interval includes zero.
