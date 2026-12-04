"""03_get_prices.py — download daily OHLC (split/dividend-adjusted) and 5-minute bars from Yahoo Finance via yfinance.
Outputs: raw/prices/daily_<ticker>.csv, raw/prices/m5_<ticker>.csv (US-hours tickers only), raw/prices/universe.csv
"""
import sys, time
from pathlib import Path
import pandas as pd, yfinance as yf
RAW = Path(sys.argv[1]); RAW.mkdir(parents=True, exist_ok=True)
U = [  # ticker, group, role, region
 ("PWR","grid","treated","US"),("MYRG","grid","treated","US"),("GEV","grid","treated","US"),("ETN","grid","treated","US"),("HUBB","grid","treated","US"),
 ("WMB","pipelines","treated","US"),("KMI","pipelines","treated","US"),("ET","pipelines","treated","US"),("DTM","pipelines","treated","US"),
 ("LNG","lng","treated","US"),("VG","lng","treated","US"),("NEXT","lng","treated","US"),
 ("XOP","upstream","treated","US"),
 ("FSLR","solar","treated","US"),("NXT","solar","treated","US"),("ARRY","solar","treated","US"),
 ("NEE","renew_dev","treated","US"),("AES","renew_dev","treated","US"),("CWEN","renew_dev","treated","US"),
 ("ORA","geothermal","treated","US"),
 ("MP","mining","treated","US"),("LAC","mining","treated","US"),("PPTA","mining","treated","US"),
 ("EQIX","datacenter","treated","US"),("DLR","datacenter","treated","US"),
 ("TAN","etf_chatgpt","treated","US"),("ICLN","etf_chatgpt","treated","US"),("GRID","etf_chatgpt","treated","US"),("XLU","etf_chatgpt","treated","US"),
 ("XLE","etf_chatgpt","treated","US"),("AMLP","etf_chatgpt","treated","US"),("XME","etf_chatgpt","treated","US"),
 ("SPY","factor","control","US"),("SMH","factor","control","US"),("CL=F","factor","control","US"),("NG=F","factor","control","US"),("^TNX","factor","control","US"),
 ("EXSA.DE","factor","control","EU"),
 ("SPIE.PA","grid","peer","EU"),("NEX.PA","grid","peer","EU"),
 ("SRG.MI","pipelines","peer","EU"),("ENG.MC","pipelines","peer","EU"),
 ("S92.DE","solar","peer","EU"),("JKS","solar","peer","US"),("DQ","solar","peer","US"),
 ("SSE.L","renew_dev","peer","EU"),("ERG.MI","renew_dev","peer","EU"),
]
pd.DataFrame(U, columns=["ticker","group","role","region"]).to_csv(RAW/"universe.csv", index=False)
for tk, g, role, reg in U:
    d = yf.download(tk, start="2025-09-01", end="2026-12-04", auto_adjust=True, progress=False, multi_level_index=False)
    d.to_csv(RAW/f"daily_{tk}.csv"); n5 = ""
    if reg == "US" and tk not in ("CL=F","NG=F","^TNX"):
        m = yf.download(tk, period="60d", interval="5m", auto_adjust=True, progress=False, multi_level_index=False, prepost=False)
        m.to_csv(RAW/f"m5_{tk}.csv"); n5 = f"5m={len(m)} {m.index.min()}"
    print(f"{tk:8s} daily={len(d)} {d.index.min().date() if len(d) else None}..{d.index.max().date() if len(d) else None} {n5}")
    time.sleep(0.3)
