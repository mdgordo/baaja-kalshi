"""11_env_markets.py — did other Kalshi markets, chiefly "Will the US meet its climate goals?", move with the odds of BAAJA?
Market-on-market version of equation (3): d(q_m)_t = a_m + g_m * d(p)_t + u_mt over the same 43 trading days, where p is the
BAAJA contract's last trade at the 4pm ET close (data/dp_daily.csv) and q_m is market m's price at the same close, in points.
  q measures: "mid" = bid/ask midpoint of the last hourly candle at or before 16:00 ET (main; immune to bid-ask bounce);
              "last" = last trade at or before 16:00 ET (check). Hours with no candle carry the previous quote.
  g_m = change in market m's probability, in percentage points, from moving the BAAJA odds from 0 to 1. HC1 SEs.
  Last trade: fills that share a timestamp (one order sweeping the book) are ordered in the sweep's direction.
  Placebo (midpoint only): slide the 43 actual d(p) over every 43-day stretch of the 3 Nov 2025 - 29 Sep 2026 pre-period (185 stretches),
  regressing market m's own d(mid) on them; p = share |g_placebo| >= |g|. No controls: these are probabilities, not returns.
Liquidity: trades and contracts from the BAAJA listing (30 Sep, 6pm) to the 2 Dec close; median 4pm bid-ask spread on event days.
Inputs: raw/kalshi_env/*, data/dp_daily.csv, data/returns_daily.csv (trading-day calendar only).
Outputs: out/env_markets.csv, out/env_daily.csv, out/env_liquidity.csv, out/env_page_data.json
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
RAW, DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
TZ = "America/New_York"
EST = ("2025-11-03", "2026-09-29"); REG0, END = "2026-10-02", "2026-12-02"
W0, W1 = pd.Timestamp("2026-09-30 18:00", tz=TZ), pd.Timestamp("2026-12-02 16:00", tz=TZ)
# role: outcome = something the bill could plausibly move; placebo = outcome the bill can't move; sibling = another contract on BAAJA itself
MK = [("USCLIMATE-2030", "US meets its 2030 climate goal", "outcome"),
      ("EVSHARE-30JAN-30", "EVs above 30% of US car sales, Jan 2030", "outcome"),
      ("KXDATACENTER-30", "Nuclear data center on a military base started by 2030", "outcome"),
      ("KXWARMING-50", "World passes 2°C before 2050", "outcome"),
      ("USCLIMATE-2025", "US met its 2025 climate goal", "placebo"),
      ("EUCLIMATE-2030", "EU meets its 2030 climate goal", "placebo"),
      ("INDIACLIMATE-30", "India meets its 2030 climate goal", "placebo"),
      ("KXRATEPAYERLAW-26SEP-YES", "Data-center power-cost standards become law in 2026", "sibling")]
THIN = [("KX48ETAXCREDIT-26MAY", "Solar investment tax credit (48E) reinstated by 2029"),
        ("KXMEWIND-26AUG-27JUL01", "Maine approves northern wind and transmission contracts"),
        ("KXNJATL-26AUG-27JUL01", "Interior terminates an Atlantic Shores offshore wind lease"),
        ("KXFERCPJM-26JUL-27JAN01", "FERC moves to break up PJM in 2026"),
        ("KXSOLAR-26-50", "At least 50 GW of US solar installed in 2026")]

def ols_hc1(y, x):
    X = np.column_stack([np.ones(len(x)), x]); b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b; n, k = X.shape; XtXi = np.linalg.inv(X.T @ X)
    V = XtXi @ (X.T * e ** 2) @ X @ XtXi * n / (n - k)
    return float(b[1]), float(np.sqrt(V[1, 1]))

def load_trades(t):
    rows = json.loads((RAW / f"trades_{t}.json").read_text()) + json.loads((RAW / f"trades_hist_{t}.json").read_text())
    tr = pd.DataFrame(rows)
    n0 = len(tr); tr = tr.drop_duplicates("trade_id")
    tr["ts"] = pd.to_datetime(tr.created_time, utc=True, format="ISO8601").dt.tz_convert(TZ)
    tr["p"] = tr.yes_price_dollars.astype(float); tr["q"] = tr.count_fp.astype(float)
    assert tr.p.between(0, 1).all() and (tr.q > 0).all(), t
    # A taker order that sweeps several price levels is stamped with one timestamp for all its fills. Order those fills
    # in the sweep's direction so the "last trade" is where the sweep ended (highest for a Yes taker, lowest for a No taker).
    assert tr.groupby("ts").taker_side.nunique().max() == 1, t
    tr["k"] = np.where(tr.taker_side == "yes", tr.p, -tr.p)
    return tr.sort_values(["ts", "k"], kind="mergesort").set_index("ts")[["p", "q"]], n0 - len(tr)

dp = pd.read_csv(DATA / "dp_daily.csv", index_col=0, parse_dates=True)["d_main_p_last"].loc[REG0:END]
assert len(dp) == 43 and dp.notna().all()
cal = pd.read_csv(DATA / "returns_daily.csv", index_col=0, parse_dates=True).index.unique().sort_values()
cal = cal[(cal >= "2025-10-31") & (cal <= END)]
closes = cal.tz_localize(TZ) + pd.Timedelta(hours=16)
assert dp.index.isin(cal).all()

res, daily, liq, page = [], [], [], {"markets": []}
for t, label, role in MK:
    meta = json.loads((RAW / f"market_{t}.json").read_text())
    c = json.loads((RAW / f"candles_{t}_60.json").read_text())["candlesticks"]
    h = pd.DataFrame({"end": pd.to_datetime([x["end_period_ts"] for x in c], unit="s", utc=True).tz_convert(TZ),
                      "bid": [float(x["yes_bid"]["close_dollars"]) for x in c],
                      "ask": [float(x["yes_ask"]["close_dollars"]) for x in c]}).set_index("end").sort_index()
    assert h.index.is_unique and (h.ask >= h.bid).all(), t
    tr, ndup = load_trades(t)
    pos = h.index.searchsorted(closes, side="right") - 1
    q = h.iloc[np.clip(pos, 0, None)]
    d = pd.DataFrame({"bid": q.bid.to_numpy(), "ask": q.ask.to_numpy()}, index=cal)
    d.loc[pos < 0, ["bid", "ask"]] = np.nan  # no quote yet
    d["mid"] = (d.bid + d.ask) / 2; d["spread"] = d.ask - d.bid
    tpos = tr.index.searchsorted(closes, side="right") - 1
    d["last"] = np.where(tpos >= 0, tr.p.to_numpy()[np.clip(tpos, 0, None)], np.nan)
    d["ticker"] = t; daily.append(d.reset_index(names="date"))
    w = tr[(tr.index >= W0) & (tr.index <= W1)]
    pre = (d["mid"].diff() * 100).loc[EST[0]:EST[1]]
    ev = d.loc[dp.index]
    liq.append(dict(ticker=t, label=label, role=role, trades=len(w), contracts=round(w.q.sum(), 1),
                    days_with_trade=w.index.normalize().nunique(), med_spread_c=round(ev.spread.median() * 100, 2),
                    mid_start=d["mid"].loc["2026-10-01"], mid_end=d["mid"].loc[END],
                    share_days_mid_moved_1pt_pre=round((pre.abs() >= 1).mean(), 3) if pre.notna().all() else np.nan,
                    share_days_mid_moved_1pt_event=round(((d["mid"].diff() * 100).loc[dp.index].abs() >= 1).mean(), 3),
                    duplicate_trades_dropped=ndup, status=meta.get("status"), result=meta.get("result"),
                    rule=meta.get("rules_primary")))
    for meas in ["mid", "last"]:
        y = (d[meas].diff() * 100).loc[dp.index]
        assert y.notna().all(), (t, meas)
        g, se = ols_hc1(y.to_numpy(), dp.to_numpy())
        pe = (d[meas].diff() * 100).loc[EST[0]:EST[1]]
        if meas == "mid" and pe.notna().all():  # placebo on the main (midpoint) measure only
            assert len(pe) == 227, (t, len(pe))
            e, x = pe.to_numpy(), dp.to_numpy() - dp.mean()
            gs = np.array([x @ (e[k:k + 43] - e[k:k + 43].mean()) / (x @ x) for k in range(len(e) - 43 + 1)])
            pp, lo, hi, npl = float((np.abs(gs) >= abs(g)).mean()), *np.percentile(gs, [2.5, 97.5]), len(gs)
        else:
            pp = lo = hi = np.nan; npl = 0
        res.append(dict(ticker=t, label=label, role=role, measure=meas, N=len(y), gamma=g, se=se,
                        p_placebo=pp, placebo_lo=lo, placebo_hi=hi, n_placebo=npl))
    tw = tr[(tr.index >= pd.Timestamp("2026-09-29 12:00", tz=TZ)) & (tr.index <= pd.Timestamp("2026-12-03 06:00", tz=TZ))]
    page["markets"].append(dict(t=t, label=label, role=role,
        daily=[[str(i.date()), *(None if pd.isna(v) else round(float(v), 4) for v in r)] for i, r in d.loc["2026-10-01":END, ["bid", "ask", "mid"]].iterrows()],
        trades=[[i.strftime("%Y-%m-%d %H:%M"), round(float(r.p), 3), round(float(r.q), 2)] for i, r in tw.iterrows()]))

for t, label in THIN:
    tr, ndup = load_trades(t); w = tr[(tr.index >= W0) & (tr.index <= W1)]
    liq.append(dict(ticker=t, label=label, role="thin", trades=len(w), contracts=round(w.q.sum(), 1),
                    days_with_trade=w.index.normalize().nunique(), duplicate_trades_dropped=ndup))

R, L = pd.DataFrame(res), pd.DataFrame(liq)
R.to_csv(OUT / "env_markets.csv", index=False); L.to_csv(OUT / "env_liquidity.csv", index=False)
pd.concat(daily).to_csv(OUT / "env_daily.csv", index=False)
page["est"] = [{k: (None if isinstance(v, float) and np.isnan(v) else (round(v, 3) if isinstance(v, float) else v))
                for k, v in r.items()} for r in R.drop(columns="label").to_dict("records")]
page["liq"] = [{k: (None if isinstance(v, float) and np.isnan(v) else (round(v, 3) if isinstance(v, float) else v))
                for k, v in r.items() if k != "rule"} for r in L.to_dict("records")]
(OUT / "env_page_data.json").write_text(json.dumps(page, separators=(",", ":"), ensure_ascii=False))
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 30)
print(R.drop(columns="label").round(2).to_string(index=False))
print(L.drop(columns=["rule", "label"]).to_string(index=False))
