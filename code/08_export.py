"""08_export.py — collect results into one compact JSON for the write-up page. Inputs: data/*, out/*. Output: out/page_data.json"""
import sys, json
from pathlib import Path
import pandas as pd, numpy as np
DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
G = ["solar", "geothermal", "renew_dev", "grid", "pipelines", "lng", "upstream", "mining", "datacenter"]
r1 = lambda x: None if pd.isna(x) else round(float(x), 2)
tr = pd.read_csv(DATA / "kalshi_trades.csv")
tr = tr[tr.ticker == "KXPERMITBILL-26SEP"]
trades = [[t[:16], r1(p), r1(q)] for t, p, q in zip(tr.ts, tr.p, tr.q)]           # ET wall-clock, minute precision
dp = pd.read_csv(DATA / "dp_daily.csv", index_col=0)
daily = [[d, r1(p), None if pd.isna(x) else round(x * 100)] for d, p, x in zip(dp.index, dp.main_p_last, dp.d_main_p_last)]
AR = pd.read_csv(OUT / "ar_daily.csv")
car = {}
for spec in ["raw", "mkt", "full"]:
    w = AR[(AR.spec == spec) & AR.unit.isin(G)].pivot(index="date", columns="unit", values="ar")[G]
    assert w.notna().all().all(), spec
    car[spec] = {g: [r1(v) for v in w[g].cumsum()] for g in G}
dates = list(w.index)
gm = pd.read_csv(OUT / "gamma_daily.csv")
gam = [dict(unit=u, spec=s, g=r1(a), se=r1(b), p=r1(c), pp=r1(d)) for u, s, a, b, c, d in
       zip(gm.unit, gm.spec, gm.gamma, gm.se, gm.p_hc1, gm.p_placebo)]
it = pd.read_csv(OUT / "intraday_test.csv")
it = it[it.window.isin(["11:45-12:15", "14:05-14:35"])]
# Figure 4 benchmark = same clock window on the other days (09_checks (c)); midday is quieter than the open
st = pd.read_csv(OUT / "checks_intraday.csv").query("test == 'same_time'")
st = st.rename(columns={"window": "w"})[["w", "unit", "ar", "sd_same_time", "z", "share_ge_abs"]]
it = it.rename(columns={"window": "w"}).merge(st, on=["w", "unit"], how="left", validate="1:1")
assert it.sd_same_time.notna().all() and np.allclose(it.ar_event, it.ar, atol=1e-6), "09 and 07 disagree"
intr = [dict(w=w, unit=u, ar=r1(a), sd=r1(s), z=r1(z), p=r1(p)) for w, u, a, s, z, p in zip(it.w, it.unit, it.ar_event, it.sd_same_time, it.z_y, it.share_ge_abs)]
path = pd.read_csv(OUT / "intraday_dec1_path.csv", index_col=0)
ipath = {"t": [t[11:16] for t in path.index], **{c: [r1(v) for v in path[c]] for c in G + ["SPY"]}}
k1 = pd.read_csv(OUT / "kalshi_dec1_trades.csv")
k1 = k1[k1.ts.str[:10] == "2026-12-01"]
ktr = [[t[11:16], r1(p), r1(q)] for t, p, q in zip(k1.ts, k1.p, k1.q)]
ev = pd.read_csv(OUT / "event_days.csv", parse_dates=["date"])
ev = ev[ev.spec == "full"]
evt = [dict(d=str(d.date()), dp=int(x), **{c: r1(row[c]) for c in ["grid", "pipelines", "lng", "upstream", "solar", "renew_dev", "datacenter"]})
       for d, x, (_, row) in zip(ev.date, ev.dp_pp, ev.iterrows())]
rb = pd.read_csv(OUT / "robustness.csv")
rob = [dict(spec=s, unit=u, v=v, g=r1(g), se=r1(e)) for s, u, v, g, e in zip(rb.spec, rb.unit, rb.variant, rb.gamma, rb.se)]
meta = dict(n_trades=len(tr), contracts=round(tr.q.sum()), n_days=int(gm.N.iloc[0]), n_placebo=int(gm.n_placebo.iloc[0]))
json.dump(dict(trades=trades, daily=daily, dates=dates, car=car, gamma=gam, intraday=intr, ipath=ipath, ktr=ktr, events=evt, rob=rob, meta=meta),
          open(OUT / "page_data.json", "w"), separators=(",", ":"))
print(meta, (OUT / "page_data.json").stat().st_size, "bytes")
