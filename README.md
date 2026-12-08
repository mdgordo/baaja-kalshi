# Who wins from BAAJA? Stock prices and a prediction market

Code and data for a prediction-market event study of the Bipartisan American Affordability and Jobs Act (BAAJA), the 2026 federal permitting overhaul. It lines up every trade in Kalshi's market on whether the bill would become law with prices for 24 stocks and funds in nine exposed industries: solar, geothermal, renewable developers, grid builders, gas pipelines, LNG exporters, oil and gas producers, mine developers and data centers. A final section runs the same regression on eight other Kalshi markets, chiefly "Will the US meet its climate goals?", with placebo markets, plus a second Kalshi contract on the bill's data-center provision.

**Write-up:** https://claude.ai/artifact/TiTiZvFNUHdVNcH8G1wbH1 (the same page is in `page/index.html`).

## Method in brief

If *p* is the probability that the bill becomes law, a firm worth *V*₁ with it and *V*₀ without is worth *p·V*₁ + (1 − *p*)·*V*₀, so a change in *p* moves its stock by *γ·Δp*, with *γ* = (*V*₁ − *V*₀)/*V* (Knight 2006; Snowberg, Wolfers and Zitzewitz 2007; Meng 2017). For each industry *i* (an equal-weighted portfolio):

1. Pre-period, 3 Nov 2025 to 29 Sep 2026: r<sub>it</sub> = α<sub>i</sub> + Σ<sub>k</sub> β<sub>ik</sub> f<sub>kt</sub> + ε<sub>it</sub>
2. Abnormal return: AR<sub>it</sub> = r<sub>it</sub> − Σ<sub>k</sub> β̂<sub>ik</sub> f<sub>kt</sub> (pre-period intercept not carried forward)
3. Event window, 2 Oct to 2 Dec 2026 (43 days): AR<sub>it</sub> = a<sub>i</sub> + γ<sub>i</sub> Δp<sub>t</sub> + u<sub>it</sub>, HC1 standard errors

Here p<sub>t</sub> is the last Kalshi trade at or before the 4pm ET close; when one order fills at several prices in the same instant (Kalshi gives the fills one timestamp), it is the price where the order ended. Three versions differ in the factors f<sub>kt</sub>: none, the S&P 500 alone, or full controls (S&P 500, semiconductors, change in the 10-year yield, oil, natural gas, and foreign industry peers, with European peers at t and t+1). A placebo slides the 43 actual Kalshi changes over all 185 stretches of the pre-period. An intraday test uses five-minute bars around the 11:47am Kalshi jump on 1 December 2026.

## Running it

Python 3.11 with the packages in `requirements.txt`. Run from the repository root, in order:

| Step | Command | Does |
|---|---|---|
| 1 | `python code/01_get_kalshi.py raw/kalshi` | Downloads Kalshi trades and candlesticks (public API, no login) |
| 2 | `python code/02_clean_kalshi.py raw/kalshi data` | Trade, hourly and 4pm-close Kalshi series |
| 3 | `python code/03_get_prices.py raw/prices` | Daily and five-minute prices from Yahoo Finance (yfinance) |
| 4 | `python code/04_build_panel.py raw/prices data` | Daily returns panel and daily Kalshi changes |
| 5 | `python code/05_estimate.py data out` | Abnormal returns, γ for every industry, firm and fund, placebo p-values |
| 6 | `python code/06_diagnostics.py data out` | Event-day table, leave-one-out, other price measures, IV with the March contract |
| 7 | `python code/07_intraday.py raw/prices out data` | 1 December intraday windows |
| 8 | `python code/08_export.py data out` | `out/page_data.json`, the results embedded in the page |
| 9 | `python code/09_checks.py .` | Industry-gap tests, solar leave-outs, same-time-of-day and all-intraday-move checks |
| 10 | `python code/10_get_kalshi_env.py raw/kalshi_env` | Downloads the other Kalshi markets: rules, trades (live and historical endpoints) and hourly bid/ask candlesticks |
| 11 | `python code/11_env_markets.py raw/kalshi_env data out` | Climate and energy markets: γ on midpoints and last trades, placebo p-values, liquidity; `out/env_page_data.json` for the page |

## Data

- `raw/kalshi/`: Kalshi API responses for the KXPERMITBILL contracts, as downloaded on 3 December 2026.
- `raw/kalshi_env/`: Kalshi API responses for the other markets in the climate section (USCLIMATE, EVSHARE, DATACENTER, WARMING, EUCLIMATE, INDIACLIMATE, RATEPAYERLAW and five thin markets), as downloaded on 8 December 2026.
- `raw/prices/`: **not included** apart from `universe.csv` (the ticker list), because Yahoo Finance's terms don't allow redistributing its prices. Step 3 downloads them again.
- `data/`, `out/`: cleaned series and results, as used in the write-up.

## Reproducibility caveats

- Yahoo serves five-minute bars only for the last 60 days, so steps 7 and 9 can't be rerun from a fresh download after about late January 2027.
- Yahoo's dividend-adjusted closes are revised over time, so re-downloaded daily prices can move the estimates slightly.
- Prices run through the US close on 2 December 2026.
- Kalshi serves trades older than a rolling cutoff (about 9 October 2026 when step 10 ran) only from `/historical/trades`, so step 10 downloads both endpoints and step 11 merges them on `trade_id`.
