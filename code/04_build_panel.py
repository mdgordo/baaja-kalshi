"""04_build_panel.py — daily returns panel on the US trading calendar + Kalshi daily changes.
Inputs: raw/prices/daily_*.csv, raw/prices/universe.csv, data/kalshi_daily.csv
Outputs: data/returns_daily.csv (wide, % simple returns; ^TNX as change in yield, pp), data/dp_daily.csv
Conventions: US calendar = SPY trading dates. EU closes are forward-filled onto that calendar (holiday -> 0 return,
catch-up next day); EU '<tk>_lead' = next US-day EU return (Dimson lead, EU closes 11:30 ET). Sample truncated at 2026-12-02
(Dec 3 EU bars are intraday/partial when downloaded). AES dropped: Yahoo returns 1 daily row.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
RAW, DATA = Path(sys.argv[1]), Path(sys.argv[2])
END = "2026-12-02"
U = pd.read_csv(RAW / "universe.csv")
U = U[U.ticker != "AES"]
close = {}
for tk in U.ticker:
    d = pd.read_csv(RAW / f"daily_{tk}.csv", index_col=0, parse_dates=True)
    assert d.index.is_unique and d["Close"].notna().all(), tk
    close[tk] = d["Close"].loc[:END]
cal = close["SPY"].index
R = pd.DataFrame(index=cal)
for tk, s in close.items():
    s2 = s.reindex(cal.union(s.index)).ffill().reindex(cal)   # carry last available close onto US calendar
    nmiss = s.reindex(cal).isna().sum()
    if tk == "^TNX":
        R[tk] = s2.diff()                                     # change in 10y yield, percentage points
    else:
        R[tk] = s2.pct_change() * 100
    if nmiss: print(f"{tk}: {nmiss} US trading days with no own close (ffilled -> 0 return)")
eu = U.loc[U.region == "EU", "ticker"]
for tk in eu:
    R[f"{tk}_lead"] = R[tk].shift(-1)
R = R.iloc[1:]
R.index.name = "date"
R.to_csv(DATA / "returns_daily.csv")
print("returns panel:", R.shape, R.index.min().date(), R.index.max().date())
# sanity: extreme daily moves
x = R.drop(columns=[c for c in R if c.endswith("_lead") or c == "^TNX"])
big = x.stack()[x.stack().abs() > 15]
print("daily |returns| > 15%:\n", big.round(1).to_string())

# Kalshi daily changes on the US calendar
k = pd.read_csv(DATA / "kalshi_daily.csv", parse_dates=["date"])
out = pd.DataFrame(index=cal)
for t, lab in [("KXPERMITBILL-26SEP", "main"), ("KXPERMITBILL-26SEP-27MAR01", "alt")]:
    kk = k[k.ticker == t].set_index("date")
    for v in ["p_last", "p_mid", "p_vwap3"]:
        s = kk[v] if v != "p_mid" else kk["p_mid"].fillna(kk["p_last"])
        out[f"{lab}_{v}"] = s.reindex(cal)
for c in list(out):
    out[f"d_{c}"] = out[c].diff()
out.index.name = "date"
out = out.loc["2026-09-30":END]
out.to_csv(DATA / "dp_daily.csv")
print(out[["main_p_last", "d_main_p_last", "d_main_p_mid", "d_alt_p_last"]].round(3).to_string())
