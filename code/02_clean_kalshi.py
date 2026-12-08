"""02_clean_kalshi.py — clean Kalshi trades/candles into (i) trade-level CSV, (ii) hourly quote panel,
(iii) a daily series sampled at the US equity close (16:00 ET) for the BAAJA enactment contracts.
Inputs: raw/kalshi/trades_*.json, candles_*_60.json. Outputs: data/kalshi_trades.csv, data/kalshi_hourly.csv, data/kalshi_daily.csv
p definitions (all in probability units 0-1):
  p_last : last trade price at/before 16:00 ET. Kalshi stamps every fill of one order that sweeps several price levels
           with the same timestamp, so tied fills are ordered in the sweep's direction (ascending price for a Yes taker,
           descending for a No taker) and the last trade is where the sweep ended.
  p_vwap3: VWAP of trades in [13:00,16:00] ET that day; falls back to p_last if no trades in window
  p_mid  : bid/ask midpoint from the hourly candle ending 16:00 ET (NaN if spread > 0.10)
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
RAW, DATA = Path(sys.argv[1]), Path(sys.argv[2]); DATA.mkdir(exist_ok=True)
TZ = "America/New_York"
MAIN, ALT = "KXPERMITBILL-26SEP", "KXPERMITBILL-26SEP-27MAR01"

# ---- trades
rows = []
for t in [MAIN, ALT, "KXPERMITBILL-26NOV-26DEC05", "KXPERMITBILL-26NOV-27JAN03"]:
    tr = pd.DataFrame(json.loads((RAW / f"trades_{t}.json").read_text()))
    assert tr.trade_id.is_unique, t
    tr["ticker"] = t
    rows.append(tr)
tr = pd.concat(rows, ignore_index=True)
tr["ts"] = pd.to_datetime(tr.created_time, utc=True).dt.tz_convert(TZ)
tr["p"] = tr.yes_price_dollars.astype(float); tr["q"] = tr.count_fp.astype(float)
assert tr.p.between(0, 1).all() and (tr.q > 0).all()
assert tr.groupby(["ticker", "ts"]).taker_side.nunique().max() == 1  # one order per timestamp
tr["k"] = np.where(tr.taker_side == "yes", tr.p, -tr.p)
tr = tr.sort_values(["ticker", "ts", "k"], kind="mergesort")[["ticker", "ts", "p", "q", "taker_side", "trade_id"]]
tr.to_csv(DATA / "kalshi_trades.csv", index=False)
print("trades by ticker:\n", tr.groupby("ticker").agg(n=("p", "size"), contracts=("q", "sum"), first=("ts", "min"), last=("ts", "max")))

# ---- hourly quotes
hrs = []
for t in [MAIN, ALT]:
    c = json.loads((RAW / f"candles_{t}_60.json").read_text())["candlesticks"]
    h = pd.DataFrame({"end": pd.to_datetime([x["end_period_ts"] for x in c], unit="s", utc=True).tz_convert(TZ),
                      "bid": [float(x["yes_bid"]["close_dollars"]) for x in c],
                      "ask": [float(x["yes_ask"]["close_dollars"]) for x in c],
                      "vol": [float(x["volume_fp"]) for x in c]})
    h["ticker"] = t
    hrs.append(h)
hr = pd.concat(hrs, ignore_index=True)
hr["mid"] = (hr.bid + hr.ask) / 2; hr["spread"] = hr.ask - hr.bid
assert (hr.spread >= 0).all()
hr.to_csv(DATA / "kalshi_hourly.csv", index=False)

# ---- daily at 16:00 ET, all calendar days from first trade to Dec 2
days = pd.date_range("2026-09-30", "2026-12-02", freq="D", tz=TZ)
out = []
for t in [MAIN, ALT]:
    tt = tr[tr.ticker == t].set_index("ts")  # keep the sweep order set above; do not re-sort
    assert tt.index.is_monotonic_increasing
    hh = hr[hr.ticker == t].set_index("end").sort_index()
    for d in days:
        close = d + pd.Timedelta(hours=16)
        before = tt[tt.index <= close]
        p_last = before.p.iloc[-1] if len(before) else np.nan
        w = before[before.index >= close - pd.Timedelta(hours=3)]
        p_vwap3 = (w.p * w.q).sum() / w.q.sum() if len(w) else p_last
        hq = hh[hh.index <= close]
        if len(hq):
            q = hq.iloc[-1]; p_mid = q.mid if q.spread <= 0.10 else np.nan; spr = q.spread
        else:
            p_mid = spr = np.nan
        vol_day = tt[(tt.index > close - pd.Timedelta(days=1)) & (tt.index <= close)].q.sum()
        out.append(dict(ticker=t, date=d.date(), p_last=p_last, p_vwap3=p_vwap3, p_mid=p_mid, spread_16=spr, contracts_24h=vol_day))
dd = pd.DataFrame(out)
dd.to_csv(DATA / "kalshi_daily.csv", index=False)
m = dd[dd.ticker == MAIN].set_index("date")
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
print(m[["p_last", "p_vwap3", "p_mid", "spread_16", "contracts_24h"]].round(3).to_string())
print("spread at 16:00 quantiles:", m.spread_16.quantile([.1, .25, .5, .75, .9]).round(2).to_dict())
