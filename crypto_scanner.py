import os, json, time, html, logging
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode, unquote_plus
import numpy as np, pandas as pd, requests

# ============================================================
# [BOT 2: QUANT STAT + MOMENTUM PRO]
# Unique Strategy: Linear Regression + Z-Score + CCI + Awesome Osc
#                  + Williams %R + ROC + VWMA + Volume Spike
# Top 50 Coins | 4/4 MTF (4h/1h/30m/15m) | BTC 1h Filter | 95%+
# ============================================================

TOKEN = (os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or "9129289068:AAGZaRSJkVKZaijXTyOZOok0OCVdZCNjzxk").strip()
CHAT = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "8614440597").strip()
CS_KEY = os.getenv("COINSWITCH_API_KEY", "").strip()
CS_SECRET = os.getenv("COINSWITCH_SECRET_KEY", "").strip()

STATE_FILE = "crypto_scanner_state.json"
TF_MIN = 15                  # Entry candle: 15m
MTF_TIMEFRAMES = [("4h", 240), ("1h", 60), ("30m", 30), ("15m", 15)]
MAX_COINS = 50               # Top 50 coins scan honge
MAX_SIGNALS = 1              # Ek run mein #1 sabse strong signal
MAX_DAILY_SIGNALS = 6        # Din mein max 6 confirmed signals
COOLDOWN_MINUTES = 180       # 3 ghante tak ek coin repeat nahi hoga
MIN_CONFIDENCE_PCT = 95.0    # 95%+ strict confirmation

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
    df = df[df["time"] + tf_min * 60000 <= now]      # Sirf closed candle
    if len(df) < 100 or now - df["time"].iloc[-1] > 4 * tf_min * 60000:
        return None
    return df.reset_index(drop=True)


def resample_ohlcv(df, rule):
    temp = df.copy()
    temp["dt"] = pd.to_datetime(temp["time"], unit="ms")
    out = temp.set_index("dt").resample(rule).agg({
        "time": "first",
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    }).dropna().reset_index(drop=True)
    return out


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


# ---------------- UNIQUE QUANT INDICATORS ----------------
def linear_reg_slope(series, window=20):
    y = series.iloc[-window:].values
    if len(y) < window or np.isnan(y).any():
        return 0.0
    x = np.arange(window)
    slope = np.polyfit(x, y, 1)[0]
    return float(slope)


def calc_vwma(close, volume, period=20):
    return (close * volume).rolling(period).sum() / volume.rolling(period).sum().replace(0, np.nan)


def get_tf_bias(df):
    c, v = df["close"], df["volume"]
    vwma20 = calc_vwma(c, v, 20)
    slope = linear_reg_slope(c, 20)
    med = (df["high"] + df["low"]) / 2
    ao = med.rolling(5).mean() - med.rolling(34).mean()

    bull = sum([
        slope > 0,
        c.iloc[-1] > vwma20.iloc[-1],
        ao.iloc[-1] > 0,
    ])
    bear = sum([
        slope < 0,
        c.iloc[-1] < vwma20.iloc[-1],
        ao.iloc[-1] < 0,
    ])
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


def analyze_quant(df):
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    x = float(c.iloc[-1])

    # ATR (14) for SL / Targets
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.ewm(alpha=1/14, adjust=False).mean().iloc[-1])
    if np.isnan(atr) or atr <= 0:
        return None

    # 1. VWMA (20) & Slope
    vwma20 = calc_vwma(c, v, 20)
    vwma_val = float(vwma20.iloc[-1])
    vwma_prev = float(vwma20.iloc[-2])

    # 2. Linear Regression Slope (20)
    lr_slope = linear_reg_slope(c, 20)

    # 3. Statistical Z-Score (20)
    mean20 = float(c.rolling(20).mean().iloc[-1])
    std20 = float(c.rolling(20).std().iloc[-1])
    zscore = (x - mean20) / std20 if std20 > 0 else 0.0

    # 4. CCI (20)
    tp = (h + l + c) / 3
    tp_ma = tp.rolling(20).mean()
    tp_mad = tp.rolling(20).apply(lambda y: np.abs(y - y.mean()).mean(), raw=True).replace(0, np.nan)
    cci = (tp - tp_ma) / (0.015 * tp_mad)
    cci_now, cci_prev = float(cci.iloc[-1]), float(cci.iloc[-2])

    # 5. Awesome Oscillator (5/34)
    med = (h + l) / 2
    ao = med.rolling(5).mean() - med.rolling(34).mean()
    ao_now, ao_prev = float(ao.iloc[-1]), float(ao.iloc[-2])

    # 6. Williams %R (14)
    hh14 = h.rolling(14).max()
    ll14 = l.rolling(14).min()
    willr = -100 * (hh14 - c) / (hh14 - ll14).replace(0, np.nan)
    willr_now = float(willr.iloc[-1])

    # 7. Rate of Change (ROC 10)
    roc = float(c.pct_change(10).iloc[-1] * 100)

    # 8. Volume Ratio & Price Action Close
    vol_ma = float(v.rolling(20).mean().iloc[-1])
    vol_ratio = float(v.iloc[-1]) / vol_ma if vol_ma > 0 else 1.0
    support = float(l.iloc[-40:-1].min())
    resist = float(h.iloc[-40:-1].max())

    # 10-Point Unique Quant Checklist (Zero Overlap with Bots 1, 3, 4, 5)
    buy_checks = [
        lr_slope > 0,                        # Linear Regression Uptrend
        x > vwma_val and vwma_val > vwma_prev, # Rising VWMA Support
        0.0 <= zscore <= 2.2,                # Healthy Statistical Up-Move
        cci_now > 50 and cci_now > cci_prev, # CCI Bullish Momentum
        ao_now > 0 and ao_now > ao_prev,     # Awesome Osc Accelerating Up
        -50 < willr_now < -5,                # Williams %R Bull Zone
        roc > 0.2,                           # Positive Rate of Change
        vol_ratio >= 1.15,                   # Above Average Volume
        x > float(o.iloc[-1]),               # Bullish Candle Close
        (resist - x) > (1.5 * atr),          # Room to Resistance
    ]

    sell_checks = [
        lr_slope < 0,                        # Linear Regression Downtrend
        x < vwma_val and vwma_val < vwma_prev, # Falling VWMA Resistance
        -2.2 <= zscore <= 0.0,               # Healthy Statistical Down-Move
        cci_now < -50 and cci_now < cci_prev,# CCI Bearish Momentum
        ao_now < 0 and ao_now < ao_prev,     # Awesome Osc Accelerating Down
        -95 < willr_now < -50,               # Williams %R Bear Zone
        roc < -0.2,                          # Negative Rate of Change
        vol_ratio >= 1.15,                   # Above Average Volume
        x < float(o.iloc[-1]),               # Bearish Candle Close
        (x - support) > (1.5 * atr),         # Room to Support
    ]

    buy_pct = (sum(buy_checks) / len(buy_checks)) * 100
    sell_pct = (sum(sell_checks) / len(sell_checks)) * 100

    for side, pct, s in (("BUY", buy_pct, 1), ("SELL", sell_pct, -1)):
        if pct < MIN_CONFIDENCE_PCT:
            continue
        risk = atr * 2.0
        return {
            "side": side,
            "entry": x,
            "sl": x - s * risk,
            "targets": [x + s * m * risk for m in (1.5, 2.5, 3.5)],
            "support": support,
            "resist": resist,
            "match": sum(buy_checks if s == 1 else sell_checks),
            "count": 10,
            "match_pct": round(pct, 1),
            "setup": f"LinReg + VWMA + Z:{zscore:.2f} | CCI:{cci_now:.0f} | %R:{willr_now:.0f} | ROC:{roc:.2f}% | Vol:{vol_ratio:.2f}x"
        }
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
        # CoinDCX sirf 1h aur 15m fetch karein (30m aur 4h resample honge -> ZERO 422 error)
        for tf_str, tf_m in [("1h", 60), ("15m", 15)]:
            df_tf = dcx_candles(pair, interval=tf_str, tf_min=tf_m, limit=250) if exch == "CoinDCX" else cs_candles(pair, tf_min=tf_m, limit=250)
            time.sleep(0.25)
            if df_tf is None:
                return "skip"
            dfs[tf_str] = df_tf

        # 15m -> 30m resample
        df_30m = resample_ohlcv(dfs["15m"], "30min")
        if len(df_30m) < 50:
            return "skip"
        dfs["30m"] = df_30m

        # 1h -> 4h resample
        df_4h = resample_ohlcv(dfs["1h"], "4h")
        if len(df_4h) < 50:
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

        # Strict BTC 1h 2-Side Trend Filter (BULLISH -> BUY only, BEARISH -> SELL only; skip for BTC & Gold)
        base = name.split("/")[0].upper()
        if base not in ("BTC", "PAXG", "XAUT"):
            if mtf_side == "BUY" and btc_trend != 1:
                return "none"
            if mtf_side == "SELL" and btc_trend != -1:
                return "none"

        df = dfs["15m"]
        value = (df["close"] * df["volume"]).iloc[-24:].sum()
        if value < (500000 if name.endswith("INR") else 6000):
            return "skip"

        sig = analyze_quant(df)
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
            f"📊 <b>[BOT 2: QUANT STAT + MOMENTUM PRO] ({s['match_pct']}%)</b>",
            f"{'🟢' if buy else '🔴'} <b>{s['exch']} {html.escape(s['name'])} — {s['side']}</b>",
            f"📈 MTF: 4/4 (4h/1h/30m/15m) | BTC 1h: {btc_txt}",
            "" if buy else "(Spot: holding ho to niklo, short nahi)",
            f"💰 Entry: {p(s['entry'])}",
            *[f"🎯 T{i} ({r}R): {p(t)}" for i, (r, t) in enumerate(zip((1.5, 2.5, 3.5), s["targets"]), 1)],
            f"🛡️ SL (2.0x ATR): {p(s['sl'])}",
            f"🧱 Support: {p(s['support'])} | Resistance: {p(s['resist'])}",
            f"📊 {s['match']}/{s['count']} Quant Checks Passed",
            f"📐 {s['setup']}",
            f"⏰ {TF_MIN} min candle"]))
        state["last_signals"][key] = now
        daily[today] = daily.get(today, 0) + 1
        sent_this_run += 1
        time.sleep(1)

    save_state(state)


if __name__ == "__main__":
    main()
