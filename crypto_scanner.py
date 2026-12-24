import os, json, time, html, logging
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode, unquote_plus
import numpy as np, pandas as pd, requests

# CoinDCX + CoinSwitch PRO spot signal scanner. Order NAHI lagata.
TOKEN = (os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or "9129289068:AAGZaRSJkVKZaijXTyOZOok0OCVdZCNjzxk").strip()
CHAT = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "8614440597").strip()
CS_KEY = os.getenv("COINSWITCH_API_KEY", "").strip()
CS_SECRET = os.getenv("COINSWITCH_SECRET_KEY", "").strip()

STATE_FILE = "crypto_scanner_state.json"
TF_MIN = 15                  # Entry candle: 15m
MTF_TIMEFRAMES = [("4h", 240), ("1h", 60), ("30m", 30), ("15m", 15)]
MAX_COINS = 50               # Top 50 coins scan honge
MAX_SIGNALS = 1              # ek run me sirf #1 sabse strong signal
MAX_DAILY_SIGNALS = 6        # din mein max 6 confirmed signals
COOLDOWN_MINUTES = 180       # 3 ghante tak ek coin repeat nahi hoga
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
                data.setdefault("last_signals", {})
                data.setdefault("daily", {})
                return data
        except Exception:
            pass
    return {"last_signals": {}, "daily": {}}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def get_json(url, **kw):
    for n in range(3):
        r = requests.get(url, timeout=15, **kw)
        if r.status_code != 429:
            r.raise_for_status()
            return r.json()
        time.sleep(5 * (n + 1))
    raise RuntimeError("Rate limit")


def frame(rows, names, tf_min=TF_MIN):
    if not rows:
        return None
    df = pd.DataFrame(rows).rename(columns=names)
    df = df[["time", "open", "high", "low", "close", "volume"]].astype(float)
    df = df.sort_values("time").reset_index(drop=True)
    now = time.time() * 1000
    df = df[df["time"] + tf_min * 60000 <= now]      # sirf band candle
    if len(df) < 100 or now - df["time"].iloc[-1] > 4 * tf_min * 60000:
        return None                                  # kam ya purana data
    return df.reset_index(drop=True)


# ---------------- DATA ----------------
def dcx_markets():
    best = {}
    for m in get_json("https://api.coindcx.com/exchange/v1/markets_details"):
        quote = m.get("base_currency_short_name")
        coin = m.get("target_currency_short_name")
        if m.get("status") != "active" or quote not in ("INR", "USDT"):
            continue
        if coin not in best or quote == "INR":
            best[coin] = ("CoinDCX", f"{coin}/{quote}", m["pair"])
    return list(best.values())[:MAX_COINS]


def dcx_candles(pair, interval="15m", tf_min=15, limit=300):
    rows = get_json("https://public.coindcx.com/market_data/candles",
                    params={"pair": pair, "interval": interval, "limit": limit})
    return frame(rows, {}, tf_min=tf_min)


def cs_get(path, params):
    from cryptography.hazmat.primitives.asymmetric import ed25519
    full = path + "?" + urlencode(params)
    epoch = str(int(time.time() * 1000))
    key = ed25519.Ed25519PrivateKey.from_private_bytes(bytes.fromhex(CS_SECRET))
    sign = key.sign(("GET" + unquote_plus(full) + epoch).encode()).hex()
    return get_json("https://coinswitch.co" + full, headers={
        "Content-Type": "application/json", "X-AUTH-APIKEY": CS_KEY,
        "X-AUTH-SIGNATURE": sign, "X-AUTH-EPOCH": epoch})


def cs_markets():
    data = cs_get("/trade/api/v2/coins", {"exchange": "coinswitchx"})["data"]
    syms = data.get("coinswitchx", []) if isinstance(data, dict) else data
    return [("CoinSwitch", s, s) for s in syms][:MAX_COINS]


def cs_candles(sym, tf_min=15, limit=300):
    time.sleep(1.0)
    end = int(time.time() * 1000)
    rows = cs_get("/trade/api/v2/candles", {
        "exchange": "coinswitchx", "symbol": sym, "interval": tf_min,
        "start_time": end - limit * tf_min * 60000, "end_time": end})["data"]
    return frame(rows, {"o": "open", "h": "high", "l": "low", "c": "close",
                        "start_time": "time"}, tf_min=tf_min)


# ---------------- INDICATORS ----------------
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rma(s, n):
    return s.ewm(alpha=1 / n, adjust=False).mean()


def wma(s, n):
    w = np.arange(1, n + 1)
    return s.rolling(n).apply(lambda x: np.dot(x, w) / w.sum(), raw=True)


def get_tf_bias(df):
    c = df["close"]
    x = c.iloc[-1]
    e9 = ema(c, 9).iloc[-1]
    e15 = ema(c, 15).iloc[-1]
    e50 = ema(c, 50).iloc[-1]
    macd = (ema(c, 12) - ema(c, 26))
    sig = ema(macd, 9)
    bull = sum([e9 > e15, x > e50, macd.iloc[-1] > sig.iloc[-1]])
    bear = sum([e9 < e15, x < e50, macd.iloc[-1] < sig.iloc[-1]])
    if bull >= 2:
        return 1
    if bear >= 2:
        return -1
    return 0


def get_btc_1h_trend():
    try:
        df = dcx_candles("B-BTC_USDT", interval="1h", tf_min=60, limit=120)
        if df is not None:
            return get_tf_bias(df)
    except Exception as e:
        logging.warning("BTC 1h filter error: %s", e)
    return 0


def analyze(df):
    o, h, l, c, v = (df[k] for k in ("open", "high", "low", "close", "volume"))
    x = c.iloc[-1]
    votes = {}     # naam: (group, +1 buy / -1 sell / 0)

    def vote(group, name, buy, sell):
        votes[name] = (group, int(bool(buy)) - int(bool(sell)))

    def side(group, name, a, b):
        vote(group, name, a > b, a < b)

    def last(s):
        return s.iloc[-1]

    for n in (5, 9, 10, 15, 20, 30, 50, 100, 150, 200):
        side("trend", f"SMA{n}", x, last(c.rolling(n).mean()))
        side("trend", f"EMA{n}", x, last(ema(c, n)))
    for a, b in ((5, 13), (8, 21), (9, 15), (9, 21), (12, 26), (20, 50),
                 (21, 55), (50, 100), (50, 200), (100, 200)):
        side("trend", f"Cross{a}/{b}", last(ema(c, a)), last(ema(c, b)))
    for n in (9, 14, 21, 34, 55):
        w = wma(c, n)
        hull = wma(2 * wma(c, n // 2) - w, int(n ** 0.5))
        side("trend", f"WMA{n}", x, last(w))
        side("trend", f"HMA{n}", hull.iloc[-1], hull.iloc[-2])

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = last(rma(tr, 14))
    d = c.diff()
    tp = (h + l + c) / 3
    for n in (7, 9, 14, 21, 28):
        rsi = last(100 * rma(d.clip(lower=0), n) / rma(d.abs(), n))
        vote("momentum", f"RSI{n}", 50 < rsi < 75, 25 < rsi < 50)
    for n in (9, 14, 21, 34):
        hi, lo = h.rolling(n).max(), l.rolling(n).min()
        k = 100 * (c - lo) / (hi - lo)
        side("momentum", f"Stoch{n}", last(k), last(k.rolling(3).mean()))
        side("momentum", f"WilliamsR{n}", last(k), 50)
        mean = tp.rolling(n).mean()
        side("momentum", f"CCI{n}", tp.iloc[-1], last(mean))
    for n in (3, 5, 10, 14, 20, 30):
        side("momentum", f"ROC{n}", x, c.iloc[-1 - n])
    for a, b, s in ((12, 26, 9), (5, 35, 5), (8, 17, 9)):
        m = ema(c, a) - ema(c, b)
        side("momentum", f"MACD{a}", last(m), last(ema(m, s)))
    for n in (9, 15, 21):
        t = ema(ema(ema(c, n), n), n)
        side("momentum", f"TRIX{n}", t.iloc[-1], t.iloc[-2])
    med = (h + l) / 2
    side("momentum", "AwesomeOsc", last(med.rolling(5).mean()), last(med.rolling(34).mean()))

    up, dn = h.diff(), -l.diff()
    for n in (10, 14, 20):
        pdi = last(rma(up.where((up > dn) & (up > 0), 0), n))
        mdi = last(rma(dn.where((dn > up) & (dn > 0), 0), n))
        side("trend", f"DMI{n}", pdi, mdi)
    for n in (14, 25, 50):
        side("trend", f"Aroon{n}", np.argmax(h.iloc[-n:].values), np.argmin(l.iloc[-n:].values))
    for n in (10, 20, 30, 55):
        side("trend", f"Donchian{n}", x, (last(h.rolling(n).max()) + last(l.rolling(n).min())) / 2)
    for n in (10, 20, 50):
        mid, sd = last(c.rolling(n).mean()), last(c.rolling(n).std())
        vote("breakout", f"Bollinger{n}", x > mid + 2 * sd, x < mid - 2 * sd)
        vote("breakout", f"Keltner{n}", x > last(ema(c, n)) + 1.5 * atr,
             x < last(ema(c, n)) - 1.5 * atr)
    mid = lambda n: (h.rolling(n).max() + l.rolling(n).min()) / 2
    side("trend", "Ichimoku TK", last(mid(9)), last(mid(26)))
    side("trend", "Ichimoku Cloud", x, ((mid(9) + mid(26)) / 2).iloc[-27])
    side("trend", "Ichimoku SpanB", x, mid(52).iloc[-27])

    flow = ((c - l) - (h - c)) / (h - l).replace(0, np.nan) * v
    for n in (14, 20, 30):
        side("volume", f"CMF{n}", flow.iloc[-n:].sum(), 0)
        side("volume", f"VWAP{n}", x, (tp * v).iloc[-n:].sum() / v.iloc[-n:].sum())
        mf = (tp * v) * np.sign(tp.diff())
        side("volume", f"MFI{n}", mf.iloc[-n:].sum(), 0)
    obv = (np.sign(d).fillna(0) * v).cumsum()
    for n in (10, 20, 50):
        side("volume", f"OBV{n}", last(obv), last(ema(obv, n)))
    spike = v.iloc[-1] > 1.5 * v.iloc[-21:-1].mean()
    vote("volume", "VolumeSpike", spike and x > o.iloc[-1], spike and x < o.iloc[-1])

    # Smart Money + price action
    for n in (10, 20, 50):
        sup, res = l.iloc[-n - 1:-1].min(), h.iloc[-n - 1:-1].max()
        vote("smc", f"LiquiditySweep{n}", l.iloc[-1] < sup < x, h.iloc[-1] > res > x)
        vote("smc", f"BOS{n}", x > res, x < sup)
    trend_up = c.iloc[-30] < c.iloc[-6]
    vote("smc", "CHoCH", not trend_up and x > h.iloc[-8:-1].max(),
         trend_up and x < l.iloc[-8:-1].min())
    bull_gap = any(l.iloc[i] > h.iloc[i - 2] and l.iloc[-1] <= l.iloc[i] and x > h.iloc[i - 2]
                   for i in range(-8, -1))
    bear_gap = any(h.iloc[i] < l.iloc[i - 2] and h.iloc[-1] >= h.iloc[i] and x < l.iloc[i - 2]
                   for i in range(-8, -1))
    vote("smc", "FVG Retest", bull_gap, bear_gap)
    ob_bull = ob_bear = False
    for i in range(-30, -3):
        if c.iloc[i] < o.iloc[i] and c.iloc[i + 2] - h.iloc[i] > atr:
            ob_bull |= l.iloc[-1] <= h.iloc[i] and x > l.iloc[i]
        if c.iloc[i] > o.iloc[i] and l.iloc[i] - c.iloc[i + 2] > atr:
            ob_bear |= h.iloc[-1] >= l.iloc[i] and x < h.iloc[i]
    vote("smc", "OrderBlock", ob_bull, ob_bear)
    support, resist = l.iloc[-50:-1].min(), h.iloc[-50:-1].max()
    vote("smc", "DemandZone", l.iloc[-1] <= support + 0.5 * atr and x > o.iloc[-1],
         h.iloc[-1] >= resist - 0.5 * atr and x < o.iloc[-1])
    a_l, b_l = l.iloc[-40:-20].min(), l.iloc[-20:-1].min()
    a_h, b_h = h.iloc[-40:-20].max(), h.iloc[-20:-1].max()
    vote("smc", "DoubleBottom/Top", abs(a_l - b_l) < 0.3 * atr and x > c.iloc[-5],
         abs(a_h - b_h) < 0.3 * atr and x < c.iloc[-5])

    body = c - o
    size = body.abs().iloc[-1]
    upper = h.iloc[-1] - max(o.iloc[-1], x)
    lower = min(o.iloc[-1], x) - l.iloc[-1]
    b1, b2, b3 = body.iloc[-1], body.iloc[-2], body.iloc[-3]
    vote("candle", "Engulfing", b2 < 0 < b1 and b1 > -b2, b1 < 0 < b2 and -b1 > b2)
    vote("candle", "Hammer/ShootingStar", lower > 2 * size > 0 and upper < size,
         upper > 2 * size > 0 and lower < size)
    vote("candle", "Morning/EveningStar", b3 < 0 and abs(b2) < 0.5 * -b3 and b1 > 0.5 * -b3,
         b3 > 0 and abs(b2) < 0.5 * b3 and -b1 > 0.5 * b3)
    vote("candle", "3Soldiers/Crows", min(b1, b2, b3) > 0, max(b1, b2, b3) < 0)
    vote("candle", "Marubozu", b1 > atr and upper + lower < 0.2 * size,
         -b1 > atr and upper + lower < 0.2 * size)

    # ---------------- STRICT 95%+ CONFIRMATION ----------------
    for s, label in ((1, "BUY"), (-1, "SELL")):
        def share(group):
            g = [val for grp, val in votes.values() if grp == group]
            return sum(val == s for val in g) / len(g)

        smc = [n for n, (grp, val) in votes.items() if grp in ("smc", "candle") and val == s]
        smc_main = [n for n in smc if votes[n][0] == "smc"]
        total = sum(val == s for _, val in votes.values())
        match_pct = (total / len(votes)) * 100
        if not (match_pct >= 95.0 and share("trend") >= 0.85
                and share("momentum") >= 0.80 and share("volume") >= 0.70
                and len(smc_main) >= 2 and len(smc) >= 3):
            continue
        risk = atr * 2.0
        level = resist if s == 1 else support
        if 0 < (level - x) * s < risk:      # aage turant deewar hai
            continue
        return {"side": label, "entry": x, "sl": x - s * risk,
                "targets": [x + s * m * risk for m in (1.5, 2.5, 3.5)],
                "support": support, "resist": resist, "match": total,
                "count": len(votes), "match_pct": round(match_pct, 1),
                "setup": ", ".join(smc[:4])}
    return None


# ---------------- RUN ----------------
def p(n):
    return f"{n:.8g}"


def send(text):
    print(text)
    if TOKEN and CHAT:
        r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                          json={"chat_id": CHAT, "text": text, "parse_mode": "HTML"}, timeout=10)
        logging.info("Telegram status %s", r.status_code)


def scan(market, btc_trend):
    exch, name, pair = market
    try:
        dfs = {}
        # CoinDCX 4h interval support nahi karta, isliye 1h/30m/15m fetch karke 4h khud banayein
        for tf_str, tf_m in [("1h", 60), ("30m", 30), ("15m", 15)]:
            df_tf = dcx_candles(pair, interval=tf_str, tf_min=tf_m, limit=250) if exch == "CoinDCX" else cs_candles(pair, tf_min=tf_m, limit=250)
            time.sleep(0.25)  # Rate limit safe delay
            if df_tf is None:
                return "skip"
            dfs[tf_str] = df_tf

        # Resample 1h -> 4h (OHLCV)
        df_4h = dfs["1h"].copy()
        df_4h["dt"] = pd.to_datetime(df_4h["time"], unit="ms")
        df_4h = df_4h.set_index("dt").resample("4h").agg({
            "time": "first",
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum"
        }).dropna().reset_index(drop=True)
        if len(df_4h) < 55:
            return "skip"
        dfs["4h"] = df_4h

        # 4/4 MTF Alignment (4h, 1h, 30m, 15m)
        biases = [get_tf_bias(dfs[tf_str]) for tf_str, _ in MTF_TIMEFRAMES]
        if all(b == 1 for b in biases):
            mtf_side = "BUY"
        elif all(b == -1 for b in biases):
            mtf_side = "SELL"
        else:
            return "none"

        # BTC 1h Trend Filter (skip for BTC & Gold)
        base = name.split("/")[0].upper()
        if base not in ("BTC", "PAXG", "XAUT"):
            if mtf_side == "BUY" and btc_trend == -1:
                return "none"
            if mtf_side == "SELL" and btc_trend == 1:
                return "none"

        df = dfs["15m"]
        value = (df["close"] * df["volume"]).iloc[-24:].sum()
        if value < (500000 if name.endswith("INR") else 6000):
            return "skip"

        sig = analyze(df)
        if not sig or sig["side"] != mtf_side:
            return "none"
        return dict(sig, exch=exch, name=name)
    except Exception as e:
        logging.warning("Error %s (%s): %s", name, pair, e)
        return "error"


def main():
    state = load_state()
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    daily = state.setdefault("daily", {})
    if daily.get(today, 0) >= MAX_DAILY_SIGNALS:
        logging.info("Daily limit reached (%d/%d). Skipping scan.", daily.get(today, 0), MAX_DAILY_SIGNALS)
        return

    btc_trend = get_btc_1h_trend()
    btc_txt = "BULLISH 🟢" if btc_trend == 1 else ("BEARISH 🔴" if btc_trend == -1 else "NEUTRAL ⚪")
    logging.info("BTC 1h Trend: %s", btc_txt)

    now = time.time()
    results = []
    markets = dcx_markets()
    logging.info("CoinDCX coins (top %d): %d", MAX_COINS, len(markets))
    with ThreadPoolExecutor(2) as pool:
        results += list(pool.map(lambda m: scan(m, btc_trend), markets))
    if CS_KEY and CS_SECRET:
        try:
            cs = cs_markets()
            logging.info("CoinSwitch coins (top %d): %d", MAX_COINS, len(cs))
            results += [scan(m, btc_trend) for m in cs]
        except Exception as e:
            logging.error("CoinSwitch error: %s", e)
    else:
        logging.warning("CoinSwitch key nahi hai, sirf CoinDCX scan hua")

    signals = sorted((r for r in results if isinstance(r, dict)),
                     key=lambda r: r["match"], reverse=True)
    logging.info("Scanned %d | skip %d | error %d | signals %d", len(results),
                 results.count("skip"), results.count("error"), len(signals))

    sent_this_run = 0
    for s in signals:
        if sent_this_run >= MAX_SIGNALS or daily.get(today, 0) >= MAX_DAILY_SIGNALS:
            break
        key = f"{s['exch']}:{s['name']}"
        if (now - state["last_signals"].get(key, 0)) < COOLDOWN_MINUTES * 60:
            continue

        buy = s["side"] == "BUY"
        send("\n".join([
            f"📊 <b>[BOT 2: CRYPTO SCANNER] ({s['match_pct']}%)</b>",
            f"{'🟢' if buy else '🔴'} <b>{s['exch']} {html.escape(s['name'])} — {s['side']}</b>",
            f"📈 MTF: 4/4 (4h/1h/30m/15m) | BTC 1h: {btc_txt}",
            "" if buy else "(Spot: holding ho to niklo, short nahi)",
            f"💰 Entry: {p(s['entry'])}",
            *[f"🎯 T{i} ({r}R): {p(t)}" for i, (r, t) in enumerate(zip((1.5, 2.5, 3.5), s["targets"]), 1)],
            f"🛡️ SL (2.0x ATR): {p(s['sl'])}",
            f"🧱 Support: {p(s['support'])} | Resistance: {p(s['resist'])}",
            f"📊 {s['match']}/{s['count']} indicators saath",
            f"📐 {s['setup']}",
            f"⏰ {TF_MIN} min candle"]))
        state["last_signals"][key] = now
        daily[today] = daily.get(today, 0) + 1
        sent_this_run += 1
        time.sleep(1)

    save_state(state)


if __name__ == "__main__":
    main()
