"""06_diagnostics.py — event-day table, per-day contributions to gamma, leave-one-out, and robustness
(alternative Kalshi price definitions; IV using the Mar-1-2027 contract as instrument for the Jan-1 contract; dropping Dec 1).
Inputs: out/ar_daily.csv, data/dp_daily.csv. Outputs: out/event_days.csv, out/robustness.csv, out/contrib.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
from statsmodels.sandbox.regression.gmm import IV2SLS
DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
AR = pd.read_csv(OUT / "ar_daily.csv", parse_dates=["date"])
DP = pd.read_csv(DATA / "dp_daily.csv", index_col=0, parse_dates=True)
G = ["grid", "pipelines", "lng", "upstream", "solar", "renew_dev", "geothermal", "mining", "datacenter", "PWR", "FSLR", "NEE", "WMB", "SPY_dummy"]
W = AR.pivot_table(index=["date"], columns=["spec", "unit"], values="ar")
REG0, END = "2026-10-02", "2026-12-02"
dp = DP["d_main_p_last"].loc[REG0:END]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
key = ["2026-11-04", "2026-11-05", "2026-11-06", "2026-11-09", "2026-11-10", "2026-11-11", "2026-11-16", "2026-11-17", "2026-11-18",
       "2026-11-19", "2026-11-20", "2026-11-30", "2026-12-01", "2026-12-02"]
grp = ["grid", "pipelines", "lng", "upstream", "solar", "renew_dev", "datacenter", "PWR", "FSLR"]
tab = []
for spec in ["raw", "mkt", "full"]:
    t = W[spec].loc[key, grp].copy(); t.insert(0, "dp_pp", (DP.loc[key, "d_main_p_last"] * 100).round(0).values); t["spec"] = spec
    tab.append(t)
tab = pd.concat(tab); tab.to_csv(OUT / "event_days.csv")
print("EVENT DAYS (AR in %; dp in pp)"); print(tab.round(1).to_string())

# contributions: gamma = sum_t c_t, c_t = (dp_t - mean) * ar_t / sum (dp - mean)^2  (with-constant OLS slope)
x = dp - dp.mean(); den = (x ** 2).sum()
rows = []
for spec in ["mkt", "full"]:
    for u in ["grid", "pipelines", "solar", "upstream", "renew_dev", "datacenter", "lng"]:
        a = W[spec][u].loc[REG0:END]
        c = x * a / den
        top = c.abs().sort_values(ascending=False).index[:4]
        rows.append(dict(spec=spec, unit=u, gamma=c.sum(), **{f"top{i+1}": f"{d.date()}:{c[d]:+.1f}" for i, d in enumerate(top)}))
C = pd.DataFrame(rows); C.to_csv(OUT / "contrib.csv", index=False)
print("\nCONTRIBUTIONS of single days to gamma"); print(C.round(1).to_string(index=False))

# robustness
def ols(a, d):
    z = pd.concat([a.rename("a"), d.rename("d")], axis=1).dropna()
    f = sm.OLS(z.a, sm.add_constant(z.d)).fit(cov_type="HC1"); return f.params["d"], f.bse["d"], len(z)
rob = []
for spec in ["mkt", "full"]:
    for u in ["grid", "pipelines", "lng", "upstream", "solar", "renew_dev", "geothermal", "mining", "datacenter"]:
        a = W[spec][u].loc[REG0:END]
        for lab, d in [("last trade (main)", DP["d_main_p_last"]), ("bid-ask mid", DP["d_main_p_mid"]), ("3h VWAP", DP["d_main_p_vwap3"])]:
            g, s, n = ols(a, d.loc[REG0:END]); rob.append(dict(spec=spec, unit=u, variant=lab, gamma=g, se=s, N=n))
        g, s, n = ols(a.drop(pd.Timestamp("2026-12-01")), dp.drop(pd.Timestamp("2026-12-01")))
        rob.append(dict(spec=spec, unit=u, variant="drop Dec 1", gamma=g, se=s, N=n))
        # IV: instrument main dp with alt-contract dp (independent trades -> independent measurement error)
        z = pd.concat([a.rename("a"), dp.rename("d"), DP["d_alt_p_last"].rename("z")], axis=1).dropna()
        fs = sm.OLS(z.d, sm.add_constant(z.z)).fit(cov_type="HC1")
        iv = IV2SLS(z.a, sm.add_constant(z.d), sm.add_constant(z.z)).fit()
        rob.append(dict(spec=spec, unit=u, variant=f"IV w/ Mar-1 contract (1st-stage F={fs.tvalues['z']**2:.0f})", gamma=iv.params["d"], se=iv.bse["d"], N=len(z)))
        g, s, n = ols(a.loc[z.index], z.d); rob.append(dict(spec=spec, unit=u, variant="OLS, IV sample", gamma=g, se=s, N=n))
RB = pd.DataFrame(rob); RB.to_csv(OUT / "robustness.csv", index=False)
print("\nROBUSTNESS (full spec)"); print(RB[RB.spec == "full"].pivot(index="unit", columns="variant", values="gamma").round(1).to_string())
print(RB[RB.spec == "full"].pivot(index="unit", columns="variant", values="se").round(1).to_string())
