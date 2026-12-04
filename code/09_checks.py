"""09_checks.py: checks prompted by ChatGPT's second-round critique (Dec 3 2026).
(a) Difference portfolios: does the renewable-vs-fossil contrast itself respond to the odds? AR_diff = AR_A - AR_B
    (each leg with its own controls, as in 05); gamma on daily dp with const, HC1; placebo on differenced est residuals.
(b) Solar: leave-out of Nov 9-10 (the two days that drive the negative daily estimate).
(c) Intraday, same-clock-time placebo: Dec 1 11:45-12:15 and 14:05-14:35 vs the same window on every other day.
(d) Intraday, all Kalshi moves: AR over non-overlapping clock-hour windows (9:35-10:30, ..., 15:30-16:00) on every day
    since the market opened (Oct 1), regressed on the Kalshi change over the same window. p(T) = VWAP of the last
    trade-second at or before T (trades within one second have no reliable order). HC1 and day-clustered SEs.
Inputs: code/05_estimate.py (re-run into out/_rerun to recover its objects), raw/prices/m5_*.csv, data/kalshi_trades.csv
Outputs: out/checks_diff.csv, out/checks_intraday.csv (printed too)
"""
import sys, runpy, json
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

ROOT = Path(sys.argv[1])
sys.argv = ["05", str(ROOT / "data"), str(ROOT / "out" / "_rerun")]
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(ROOT / "code" / "05_estimate.py"))
abnormal, gamma, placebo, units, dp, GROUPS = ns["abnormal"], ns["gamma"], ns["placebo"], ns["units"], ns["dp"], ns["GROUPS"]
REG0, END = ns["REG0"], ns["END"]
pd.set_option("display.width", 220)

# (a) difference portfolios -------------------------------------------------------------------------------
LEGS = {"renew_dev - pipelines": (["renew_dev"], ["pipelines"]),
        "clean - fossil": (["solar", "geothermal", "renew_dev"], ["pipelines", "lng", "upstream"]),
        "renew_dev - upstream": (["renew_dev"], ["upstream"])}
rows = []
for name, (A, B) in LEGS.items():
    for spec in ["raw", "mkt", "full"]:
        parts = {g: abnormal(units[g], spec, g)[:2] for g in A + B}
        ar = sum(parts[g][0] for g in A) / len(A) - sum(parts[g][0] for g in B) / len(B)
        res = sum(parts[g][1] for g in A) / len(A) - sum(parts[g][1] for g in B) / len(B)
        assert res.notna().all() and len(res) > 200
        gm, se, p, n, _ = gamma(ar.loc[REG0:END], dp)
        pp, npl, _ = placebo(res, dp.values, gm)
        rows.append(dict(contrast=name, spec=spec, gamma=gm, se=se, p_hc1=p, p_placebo=pp, N=n, n_placebo=npl))
D = pd.DataFrame(rows); D.to_csv(ROOT / "out" / "checks_diff.csv", index=False)
print("(a) contrasts, % value change for dp 0->1\n", D.round(3).to_string(index=False))

# (b) solar leave-out -----------------------------------------------------------------------------------------
print("\n(b) solar, dropping days")
for spec in ["mkt", "full"]:
    ar = abnormal(units["solar"], spec, "solar")[0].loc[REG0:END]
    for drop in [[], ["2026-11-09", "2026-11-10"], ["2026-12-01"], ["2026-11-09", "2026-11-10", "2026-12-01"]]:
        keep = ~ar.index.isin(pd.to_datetime(drop))
        gm, se, p, n, _ = gamma(ar[keep], dp[keep])
        print(f"  {spec:4s} drop={','.join(d[5:] for d in drop) or 'none':18s} gamma={gm:6.1f} se={se:5.1f} N={n}")

# intraday prices -----------------------------------------------------------------------------------------------
L = json.load(open(ROOT / "out" / "loadings.json"))
tick = sorted({t for m in GROUPS.values() for t in m} | {"SPY"})
px = {}
for t in tick:
    d = pd.read_csv(ROOT / "raw" / "prices" / f"m5_{t}.csv", index_col=0)
    d.index = pd.to_datetime(d.index, utc=True).tz_convert("America/New_York")
    px[t] = d["Close"]
C = pd.DataFrame(px).sort_index()
C = C[(C.index.time >= pd.Timestamp("09:30").time()) & (C.index.time <= pd.Timestamp("15:55").time())]
C.index = C.index + pd.Timedelta(minutes=5)  # same convention as 07: price at T = close of bar starting T-5
C = C.ffill(limit=2)
lr = np.log(C)
def unit_ar(diff, u):  # diff: Series (one window) or DataFrame (rows = windows); AR in %
    m = GROUPS[u]
    r = diff[m].mean(axis=1) if isinstance(diff, pd.DataFrame) else diff[m].mean()
    return 100 * (r - L[f"{u}|mkt"]["SPY"] * diff["SPY"])

# (c) same-clock-time placebo ---------------------------------------------------------------------------------
print("\n(c) Dec 1 window vs same clock window on other days (market-model AR, %)")
days = sorted({t.date() for t in lr.index})
crows = []
for t0, t1 in [("11:45", "12:15"), ("14:05", "14:35")]:
    W = {}
    for dday in days:
        a, b = pd.Timestamp(f"{dday} {t0}", tz="America/New_York"), pd.Timestamp(f"{dday} {t1}", tz="America/New_York")
        if a in lr.index and b in lr.index: W[dday] = lr.loc[b] - lr.loc[a]
    W = pd.DataFrame(W).T
    ev = pd.Timestamp("2026-12-01").date()
    for u in GROUPS:
        s = unit_ar(W, u).dropna(); e = s.loc[ev]; o = s.drop(ev)
        crows.append(dict(window=f"{t0}-{t1}", unit=u, ar=e, sd_same_time=o.std(), z=e / o.std(),
                          share_ge_abs=float((o.abs() >= abs(e)).mean()), n_days=len(o)))
    s = 100 * W["SPY"].dropna(); e = s.loc[ev]; o = s.drop(ev)
    crows.append(dict(window=f"{t0}-{t1}", unit="SPY", ar=e, sd_same_time=o.std(), z=e / o.std(),
                      share_ge_abs=float((o.abs() >= abs(e)).mean()), n_days=len(o)))
CR = pd.DataFrame(crows); print(CR.round(3).to_string(index=False))

# (d) all intraday Kalshi moves -------------------------------------------------------------------------------
k = pd.read_csv(ROOT / "data" / "kalshi_trades.csv")
k = k[k.ticker == "KXPERMITBILL-26SEP"].copy()
k["ts"] = pd.to_datetime(k.ts, utc=True).dt.tz_convert("America/New_York").dt.floor("s")
kb = k.groupby("ts").apply(lambda g: np.average(g.p, weights=g.q), include_groups=False).sort_index()  # VWAP per trade-second
def p_at(T):
    s = kb.loc[:T]
    return s.iloc[-1] if len(s) else np.nan
EDGES = ["09:35", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30", "16:00"]
wr = []
for dday in days:
    if dday < pd.Timestamp("2026-10-01").date(): continue
    for a_, b_ in zip(EDGES[:-1], EDGES[1:]):
        a, b = pd.Timestamp(f"{dday} {a_}", tz="America/New_York"), pd.Timestamp(f"{dday} {b_}", tz="America/New_York")
        if a not in lr.index or b not in lr.index: continue
        diff = lr.loc[b] - lr.loc[a]
        rec = dict(day=str(dday), w=f"{a_}-{b_}", dp=p_at(b) - p_at(a), ntr=int(((kb.index > a) & (kb.index <= b)).sum()))
        for u in GROUPS: rec[u] = unit_ar(diff, u)
        wr.append(rec)
WR = pd.DataFrame(wr).dropna(subset=["dp"])
print(f"\n(d) clock-hour windows since Oct 1: {len(WR)} windows on {WR.day.nunique()} days; "
      f"{(WR.dp != 0).sum()} with a price change, {(WR.dp.abs() >= .05).sum()} with |dp|>=5pts:")
print(WR.loc[WR.dp.abs() >= .05, ["day", "w", "dp", "ntr"]].round(3).to_string(index=False))
drows = []
for sample, S in [("all", WR), ("excl Dec 1", WR[WR.day != "2026-12-01"])]:
    for u in GROUPS:
        d = S[[u, "dp", "day"]].dropna()
        X = sm.add_constant(d.dp)
        f1 = sm.OLS(d[u], X).fit(cov_type="HC1")
        f2 = sm.OLS(d[u], X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.day)[0]})
        drows.append(dict(sample=sample, unit=u, gamma=f1.params["dp"], se_hc1=f1.bse["dp"], se_day=f2.bse["dp"],
                          t_day=f2.params["dp"] / f2.bse["dp"], N=len(d)))
DR = pd.DataFrame(drows); print(DR.round(2).to_string(index=False))
pd.concat([CR.assign(test="same_time"), DR.assign(test="all_moves")]).to_csv(ROOT / "out" / "checks_intraday.csv", index=False)

# (e) bookkeeping for the write-up ----------------------------------------------------------------------------
x = WR[WR.day != "2026-12-01"]
print(f"\n(e) excl Dec 1: {(x.dp != 0).sum()} hours with a price change, {(x.dp.abs() >= .05).sum()} with |dp|>=5pts, "
      f"of which {(x[x.dp.abs() >= .05].ntr <= 2).sum()} rest on <=2 trade-seconds")
print(WR[WR.day == "2026-12-01"][["w", "dp", "ntr", "solar", "pipelines"]].round(3).to_string(index=False))
# is Dec 1 just a volatile day for solar? SD of non-overlapping 30-min solar AR, Dec 1 excluding event windows vs other days
H = lr[(lr.index.strftime("%M").isin(["00", "30"])) | (lr.index.strftime("%H:%M") == "09:35")]
rows = []
for dday, G in H.groupby(H.index.date):
    d = G.diff().dropna(); s = unit_ar(d, "solar"); lab = d.index.strftime("%H:%M")
    rows.append(dict(day=dday, sd=s.std(), sd_excl=s[~lab.isin(["12:00", "12:30", "14:30"])].std()))
V = pd.DataFrame(rows).set_index("day"); e1 = V.loc[pd.Timestamp("2026-12-01").date(), "sd_excl"]
print(f"solar 30-min AR SD on Dec 1 excl event windows {e1:.2f}; median day {V.sd.median():.2f}; "
      f"{int((V.drop(pd.Timestamp('2026-12-01').date()).sd > e1).sum())} of {len(V) - 1} other days more volatile")
