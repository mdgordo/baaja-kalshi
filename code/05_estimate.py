"""05_estimate.py — prediction-market event study (Knight 2006 / Meng 2017 style), daily frequency.
Estimand: gamma_u = % change in unit u's equity value from moving P(BAAJA enacted) 0 -> 1, identified from
co-movement of daily abnormal returns with daily changes in the Kalshi price (both measured at the 16:00 ET close).
Specs (loadings estimated on EST window, then AR = r - X'b (slopes only, no pre-period alpha) in event window; AR regressed on dp with constant, HC1 SEs):
  raw  : no adjustment
  mkt  : market model [1, SPY]
  full : [1, SPY, SMH, d10y, USO, UNG] + industry peers (EU peers enter at t and t+1 because EU closes 11:30 ET)
Placebo: slide the actual dp path over every T-day stretch of the estimation window; p = share |gamma_placebo| >= |gamma|.
Unweighted OLS; portfolios equal-weighted. Final date: missing EU lead returns set to 0. Inputs: data/returns_daily.csv, data/dp_daily.csv. Outputs: out/*.csv
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(exist_ok=True)
EST = ("2025-11-03", "2026-09-29"); EVT0, REG0, END = "2026-09-30", "2026-10-02", "2026-12-02"
R = pd.read_csv(DATA / "returns_daily.csv", index_col=0, parse_dates=True)
DP = pd.read_csv(DATA / "dp_daily.csv", index_col=0, parse_dates=True)

GROUPS = {"grid": ["PWR", "MYRG", "GEV", "ETN", "HUBB"], "pipelines": ["WMB", "KMI", "ET", "DTM"],
          "lng": ["LNG", "VG", "NEXT"], "upstream": ["XOP"], "solar": ["FSLR", "NXT", "ARRY"],
          "renew_dev": ["NEE", "CWEN"], "geothermal": ["ORA"], "mining": ["MP", "LAC", "PPTA"],
          "datacenter": ["EQIX", "DLR"]}
ETF_PEER = {"TAN": "solar", "ICLN": "solar", "GRID": "grid", "XLU": "renew_dev", "XLE": "upstream", "AMLP": "pipelines", "XME": "mining"}
def avg(cols): return R[cols].mean(axis=1)
P = pd.DataFrame(index=R.index)
P["EUgrid"], P["EUgrid_lead"] = avg(["SPIE.PA", "NEX.PA"]), avg(["SPIE.PA_lead", "NEX.PA_lead"])
P["EUgas"], P["EUgas_lead"] = avg(["SRG.MI", "ENG.MC"]), avg(["SRG.MI_lead", "ENG.MC_lead"])
P["CNsolar"] = avg(["JKS", "DQ"]); P["EUsolar"], P["EUsolar_lead"] = R["S92.DE"], R["S92.DE_lead"]
P["EUrenew"], P["EUrenew_lead"] = avg(["SSE.L", "ERG.MI"]), avg(["SSE.L_lead", "ERG.MI_lead"])
PEERS = {"grid": ["EUgrid", "EUgrid_lead"], "pipelines": ["EUgas", "EUgas_lead"], "lng": ["EUgas", "EUgas_lead"],
         "solar": ["CNsolar", "EUsolar", "EUsolar_lead"], "renew_dev": ["EUrenew", "EUrenew_lead"],
         "geothermal": ["EUrenew", "EUrenew_lead"], "upstream": [], "mining": [], "datacenter": []}
COMMON = ["SPY", "SMH", "^TNX", "USO", "UNG"]
X_ALL = pd.concat([R[COMMON], P], axis=1)

units = {g: avg(m) for g, m in GROUPS.items()}
unit_group = {g: g for g in GROUPS}
for g, m in GROUPS.items():
    for f in m:
        if f not in units: units[f] = R[f]; unit_group[f] = g
for e, g in ETF_PEER.items(): units[e] = R[e]; unit_group[e] = g

def factors(spec, g):
    return [] if spec == "raw" else ["SPY"] if spec == "mkt" else COMMON + PEERS[g]

def abnormal(y, spec, g):
    """returns AR over full sample, in-sample est residuals, loadings"""
    if spec == "raw":
        return y.copy(), y.loc[EST[0]:EST[1]].copy(), {}
    X = sm.add_constant(X_ALL[factors(spec, g)])
    leads = [c for c in X if c.endswith("_lead")]
    if leads:  # EU next-day return not yet observed for the final US date (Dec 3 EU close pending): set to its mean, 0
        X.loc[END, leads] = X.loc[END, leads].fillna(0.0)
    e = pd.concat([y.rename("y"), X], axis=1).loc[EST[0]:EST[1]].dropna()
    assert len(e) > 200, (g, spec, len(e))
    fit = sm.OLS(e["y"], e.drop(columns="y")).fit()
    b = fit.params.drop("const")  # pre-period alpha NOT extrapolated into the event window (it would compound into CARs);
    ar = y - X[b.index].mul(b, axis=1).sum(axis=1, min_count=len(b))  # gamma regressions carry their own constant
    return ar, fit.resid, fit.params.to_dict()

def gamma(ar, dp):
    d = pd.concat([ar.rename("ar"), dp.rename("dp")], axis=1).dropna()
    f = sm.OLS(d.ar, sm.add_constant(d.dp)).fit(cov_type="HC1")
    return f.params["dp"], f.bse["dp"], f.pvalues["dp"], len(d), f.rsquared

def placebo(resid, dpv, g_hat):
    e = resid.values; T = len(dpv); x = dpv - dpv.mean()
    gs = np.array([np.dot(x, e[k:k + T] - e[k:k + T].mean()) / np.dot(x, x) for k in range(len(e) - T + 1)])
    return float(np.mean(np.abs(gs) >= abs(g_hat))), len(gs), float(np.std(gs))

dp = DP["d_main_p_last"].loc[REG0:END]
assert dp.notna().all()
rows, ars, loads = [], [], {}
for u, y in units.items():
    g = unit_group[u]
    for spec in ["raw", "mkt", "full"]:
        ar, resid, prm = abnormal(y, spec, g)
        loads[f"{u}|{spec}"] = prm
        gm, se, p, n, r2 = gamma(ar.loc[REG0:END], dp)
        pp, nplac, sdp = placebo(resid, dp.values, gm)
        rows.append(dict(unit=u, group=g, is_group=u in GROUPS, spec=spec, gamma=gm, se=se, p_hc1=p, p_placebo=pp,
                         n_placebo=nplac, sd_placebo=sdp, N=n, r2=r2, resid_sd_est=resid.std()))
        ars.append(pd.DataFrame({"date": ar.loc[EVT0:END].index, "unit": u, "spec": spec, "ar": ar.loc[EVT0:END].values}))
res = pd.DataFrame(rows); res.to_csv(OUT / "gamma_daily.csv", index=False)
AR = pd.concat(ars); AR.to_csv(OUT / "ar_daily.csv", index=False)
json.dump(loads, open(OUT / "loadings.json", "w"), indent=1)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
show = res[res.is_group].copy()
for c in ["gamma", "se"]: show[c] = show[c].round(1)
print("GROUP gammas (% value change for dp 0->1):")
print(show.pivot(index="unit", columns="spec", values=["gamma", "se", "p_placebo"]).round(2).to_string())
print("\nFIRMS/ETFs (full spec):")
print(res[(~res.is_group) & (res.spec == "full")][["unit", "group", "gamma", "se", "p_hc1", "p_placebo"]].round(2).to_string(index=False))
print("\nFIRMS/ETFs (mkt spec):")
print(res[(~res.is_group) & (res.spec == "mkt")][["unit", "group", "gamma", "se", "p_hc1", "p_placebo"]].round(2).to_string(index=False))
print("\nN event days:", len(dp), " placebo windows:", res.n_placebo.iloc[0])
