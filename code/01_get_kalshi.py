"""01_get_kalshi.py — download full trade history + hourly/daily candlesticks for the
BAAJA Kalshi markets from Kalshi's public (unauthenticated) API.
Inputs: none (network). Outputs: raw/kalshi/trades_<ticker>.json, candles_<ticker>_<interval>.json
"""
import json, sys, time, urllib.request, urllib.parse
from pathlib import Path
RAW = Path(sys.argv[1])
B = "https://api.elections.kalshi.com/trade-api/v2"
TICKERS = ["KXPERMITBILL-26SEP", "KXPERMITBILL-26SEP-27MAR01",
           "KXPERMITBILL-26NOV-26DEC05", "KXPERMITBILL-26NOV-27JAN03"]

def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"})) as r:
        return json.load(r)

start = int(time.mktime(time.strptime("2026-09-30", "%Y-%m-%d")))
end = int(time.time())
for t in TICKERS:
    trades, cursor = [], ""
    while True:
        q = {"ticker": t, "limit": 1000}
        if cursor: q["cursor"] = cursor
        d = get(f"{B}/markets/trades?{urllib.parse.urlencode(q)}")
        trades += d.get("trades", [])
        cursor = d.get("cursor") or ""
        if not cursor: break
        time.sleep(0.2)
    (RAW / f"trades_{t}.json").write_text(json.dumps(trades))
    print(t, "trades:", len(trades))
    for iv in (60, 1440):
        url = f"{B}/series/KXPERMITBILL/markets/{t}/candlesticks?start_ts={start}&end_ts={end}&period_interval={iv}"
        try:
            d = get(url)
            (RAW / f"candles_{t}_{iv}.json").write_text(json.dumps(d))
            print("  candles", iv, len(d.get("candlesticks", [])))
        except Exception as e:
            print("  candles", iv, "ERR", e)
