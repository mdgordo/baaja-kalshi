"""07_intraday.py — high-frequency event study around the one large Kalshi jump that happened during US trading hours:
Dec 1 2026, 11:47 ET (Kalshi 0.87 -> ~0.95 in 34 s; trigger not identified) and 14:07 ET (House adopts rule 213-210,
roll call 331; Kalshi ~0.95 -> 0.99 by 14:23).
AR_window = r_unit - beta_mkt * r_SPY over the window (beta from 05_estimate 'mkt' spec, daily, estimation window).
Placebo: same-length windows (5-min steps, 9:45-15:55) on every other day in the 5-min sample.
Inputs: raw/prices/m5_*.csv, out/loadings.json, data/kalshi_trades.csv. Outputs: out/intraday_dec1_path.csv, out/intraday_test.csv
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
RAW, OUT, DATA = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
GROUPS = {"grid": ["PWR", "MYRG", "GEV", "ETN", "HUBB"], "pipelines": ["WMB", "KMI", "ET", "DTM"], "lng": ["LNG", "VG", "NEXT"],
          "upstream": ["XOP"], "solar": ["FSLR", "NXT", "ARRY"], "renew_dev": ["NEE", "CWEN"], "geothermal": ["ORA"],
          "mining": ["MP", "LAC", "PPTA"], "datacenter": ["EQIX", "DLR"]}
L = json.load(open(OUT / "loadings.json"))
tick = sorted({t for m in GROUPS.values() for t in m} | {"SPY"})
px = {}
for t in tick:
    d = pd.read_csv(RAW / f"m5_{t}.csv", index_col=0)
    d.index = pd.to_datetime(d.index, utc=True).tz_convert("America/New_York")
    px[t] = d["Close"]
C = pd.DataFrame(px).sort_index()
C = C[(C.index.time >= pd.Timestamp("09:30").time()) & (C.index.time <= pd.Timestamp("15:55").time())]
# bar label = start; Close = price at label+5min. Price "at" time T = close of bar starting T-5min.
C.index = C.index + pd.Timedelta(minutes=5)
C = C.ffill(limit=2)
lr = np.log(C)
def unit_ar(lr_slice_diff, u):
    m = GROUPS[u]; r = lr_slice_diff[m].mean(axis=1) if isinstance(lr_slice_diff, pd.DataFrame) else lr_slice_diff[m].mean()
    return r - L[f"{u}|mkt"]["SPY"] * (lr_slice_diff["SPY"])

# Dec 1 path: cumulative AR since 09:35 (first bar close) and since previous close
day = lr.loc["2026-12-01"]
base = day.iloc[0]
path = pd.DataFrame({u: (day[GROUPS[u]].sub(base[GROUPS[u]])).mean(axis=1) - L[f"{u}|mkt"]["SPY"] * (day["SPY"] - base["SPY"]) for u in GROUPS})
path["SPY"] = day["SPY"] - base["SPY"]
path = path * 100
path.to_csv(OUT / "intraday_dec1_path.csv")
k = pd.read_csv(DATA / "kalshi_trades.csv", parse_dates=["ts"])
k = k[(k.ticker == "KXPERMITBILL-26SEP")]
k["ts"] = pd.to_datetime(k.ts, utc=True).dt.tz_convert("America/New_York")
k[(k.ts >= "2026-11-30 16:00-05:00") & (k.ts <= "2026-12-01 16:00-05:00")][["ts", "p", "q"]].to_csv(OUT / "kalshi_dec1_trades.csv", index=False)

# window tests
res = []
for (t0, t1) in [("11:45", "12:15"), ("11:45", "12:45"), ("11:40", "12:00"), ("14:05", "14:35"), ("13:55", "14:25")]:
    T0, T1 = pd.Timestamp(f"2026-12-01 {t0}", tz="America/New_York"), pd.Timestamp(f"2026-12-01 {t1}", tz="America/New_York")
    dlen = T1 - T0
    ev = lr.loc[T1] - lr.loc[T0]
    # placebo windows on other days
    starts = [s for s in lr.index if s.time() >= pd.Timestamp("09:45").time() and (s + dlen) in lr.index and s.date() != T0.date()]
    starts = [s for s in starts if (s + dlen).date() == s.date()]
    D = pd.DataFrame([lr.loc[s + dlen] - lr.loc[s] for s in starts], index=starts)
    for u in GROUPS:
        a_ev = float(unit_ar(ev, u)) * 100
        a_pl = unit_ar(D, u).dropna() * 100
        res.append(dict(window=f"{t0}-{t1}", unit=u, ar_event=a_ev, sd_placebo=a_pl.std(), z=a_ev / a_pl.std(),
                        p_emp=float((a_pl.abs() >= abs(a_ev)).mean()), n_placebo=len(a_pl)))
    res.append(dict(window=f"{t0}-{t1}", unit="SPY", ar_event=float(ev["SPY"]) * 100, sd_placebo=D["SPY"].std() * 100,
                    z=float(ev["SPY"]) / D["SPY"].std(), p_emp=float((D["SPY"].abs() >= abs(ev["SPY"])).mean()), n_placebo=len(D)))
R = pd.DataFrame(res); R.to_csv(OUT / "intraday_test.csv", index=False)
pd.set_option("display.width", 200)
print(R.round(3).to_string(index=False))
print("\nDec 1 cumulative AR path (%, since 09:35), selected times:")
sel = [t for t in path.index if t.strftime("%H:%M") in ("09:35", "10:00", "10:30", "11:00", "11:30", "11:45", "11:50", "12:00", "12:15", "12:45", "13:30", "14:30", "15:30", "16:00")]
print(path.loc[sel].round(2).to_string())
