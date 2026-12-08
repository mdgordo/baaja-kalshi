"""10_get_kalshi_env.py — download the other Kalshi markets used in the climate-markets section: market metadata
(rules, status), every trade from 1 Nov 2025 to 8 Dec 2026, and hourly bid/ask candlesticks over the same span.
Kalshi serves trades older than its historical cutoff (about 9 Oct 2026 at download) only from /historical/trades,
so both tiers are downloaded and merged on trade_id in step 11. Candlesticks are requested in 150-day chunks
because the API caps one request at 5,000 candles.
Inputs: none (network; Kalshi's public API, no login). Outputs: raw/kalshi_env/market_<t>.json, trades_<t>.json,
trades_hist_<t>.json, candles_<t>_60.json (candles only for ANALYSED markets).
"""
import json, sys, time, urllib.request, urllib.parse
from pathlib import Path
RAW = Path(sys.argv[1]); RAW.mkdir(parents=True, exist_ok=True)
B = "https://api.elections.kalshi.com/trade-api/v2"
T0 = int(time.mktime(time.strptime("2025-10-31", "%Y-%m-%d")))
T1 = int(time.mktime(time.strptime("2026-12-08", "%Y-%m-%d")))
# (series, market). ANALYSED: quotes and trades. THIN: trades only, to document that they are too thin to use.
ANALYSED = [("KXUSCLIMATE", "USCLIMATE-2030"), ("KXEVSHARE", "EVSHARE-30JAN-30"), ("KXDATACENTER", "KXDATACENTER-30"),
            ("KXWARMING", "KXWARMING-50"), ("KXUSCLIMATE", "USCLIMATE-2025"), ("KXEUCLIMATE", "EUCLIMATE-2030"),
            ("KXINDIACLIMATE", "INDIACLIMATE-30"), ("KXRATEPAYERLAW", "KXRATEPAYERLAW-26SEP-YES")]
THIN = [("KX48ETAXCREDIT", "KX48ETAXCREDIT-26MAY"), ("KXMEWIND", "KXMEWIND-26AUG-27JUL01"),
        ("KXNJATL", "KXNJATL-26AUG-27JUL01"), ("KXFERCPJM", "KXFERCPJM-26JUL-27JAN01"), ("KXSOLAR", "KXSOLAR-26-50")]

def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"})) as r:
        return json.load(r)

def trades(path, t):
    out, cur = [], ""
    while True:
        q = {"ticker": t, "limit": 1000, "min_ts": T0, "max_ts": T1}
        if cur: q["cursor"] = cur
        d = get(f"{B}/{path}?{urllib.parse.urlencode(q)}")
        out += d.get("trades", []); cur = d.get("cursor") or ""
        if not cur: return out
        time.sleep(0.2)

for s, t in ANALYSED + THIN:
    (RAW / f"market_{t}.json").write_text(json.dumps(get(f"{B}/markets/{t}")["market"]))
    live, hist = trades("markets/trades", t), trades("historical/trades", t)
    (RAW / f"trades_{t}.json").write_text(json.dumps(live)); (RAW / f"trades_hist_{t}.json").write_text(json.dumps(hist))
    msg = f"{t}: {len(live)} live + {len(hist)} historical trades"
    if (s, t) in ANALYSED:
        candles, a = {}, T0
        while a < T1:
            z = min(a + 150 * 86400, T1)
            d = get(f"{B}/series/{s}/markets/{t}/candlesticks?start_ts={a}&end_ts={z}&period_interval=60")
            for c in d.get("candlesticks", []): candles[c["end_period_ts"]] = c
            a = z; time.sleep(0.2)
        (RAW / f"candles_{t}_60.json").write_text(json.dumps({"candlesticks": [candles[k] for k in sorted(candles)]}))
        msg += f", {len(candles)} hourly candles"
    print(msg)
    time.sleep(0.2)
