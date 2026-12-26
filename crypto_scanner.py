import os, json, time, html, logging
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode, unquote_plus
import numpy as np, pandas as pd, requests

# ============================================================
# [BOT 2: A-to-Z QUANT + SMC + RETEST + DIVERGENCE — SELL ONLY]
# 18-Point Strict Bearish Checklist | 4/4 MTF | BTC 1h BEARISH | 95%+
# ============================================================

TOKEN = (os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or "9129289068:AAGZaRSJkVKZaijXTyOZOok0OCVdZCNjzxk").strip()
CHAT = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "8614440597").strip()
CS_KEY = os.getenv("COINSWITCH_API_KEY", "").strip()
CS_SECRET = os.getenv("COINSWITCH_SECRET_KEY", "").strip()

STATE_FILE = "crypto_scanner_state.json"
TF_MIN = 15                  # Entry candle: 15m
MTF_TIMEFRAMES = [("4h", 240), ("1h", 60), ("30m", 30), ("15m", 15)]
MAX_COINS = None             # None = A to Z sabhi active coins scan honge
MAX_SIGNALS = 1              # Ek run mein #1 sabse strong signal
MAX_DAILY_SIGNALS = 2        # Din mein sirf TOP 2 ultra-confirm signals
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


# ---------------- DATA (A TO Z COINS) ----------------
def dcx_markets():
    best = {}
    skip_coins = {"USDC", "FDUSD", "TUSD", "DAI", "BUSD", "USDD"}
    for m in get_json("https://api.coindcx.com/exchange/v1/markets_details"):
        quote = m.get("base_currency_short_name")
        coin = m.get("target_currency_short_name")
        if m.get("status") != "active" or quote not in ("INR", "USDT"):
            continue
        if not coin or coin.upper() in skip_coins or coin.upper().endswith(("UP", "DOWN", "3L", "3S", "5L", "5S")):
            continue
        if coin not in best or quote == "INR":
            best[coin] = ("CoinDCX", f"{coin}/{quote}", m["pair"])
    out = list(best.values())
    return out if MAX_COINS is None else out[:MAX_COINS]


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
    out = [("CoinSwitch", s, s) for s in syms]
    return out if MAX_COINS is None else out[:MAX_COINS]


def cs_candles(sym, tf_min=15, limit=300):
    time.sleep(1.0)
    end = int(time.time() * 1000)
    rows = cs_get("/trade/api/v2/candles", {
        "exchange": "coinswitchx", "symbol": sym, "interval": tf_min,
        "start_time": end - limit * tf_min * 60000, "end_time": end})["data"]
    return frame(rows, {"o": "open", "h": "high", "l": "low", "c": "close",
                        "start_time": "time"}, tf_min=tf_min)


# ---------------- TOP INDICATORS, CANDLES, SMC & PATTERNS ----------------
def linear_reg_slope(series, window=20):
    y = series.iloc[-window:].values
    if len(y) < window or np.isnan(y).any():
        return 0.0
    x = np.arange(window)
    return float(np.polyfit(x, y, 1)[0])


def calc_vwma(close, volume, period=20):
    return (close * volume).rolling(period).sum() / volume.rolling(period).sum().replace(0, np.nan)


def detect_bearish_candles(df):
    tags = []
    if len(df) < 4:
        return tags
    c1, c2, c3 = df.iloc[-1], df.iloc[-2], df.iloc[-3]

    def body(x): return abs(x["close"] - x["open"])
    def rng(x):  return max(x["high"] - x["low"], 1e-12)
    def uwick(x): return x["high"] - max(x["open"], x["close"])
    def lwick(x): return min(x["open"], x["close"]) - x["low"]
    def is_bull(x): return x["close"] > x["open"]
    def is_bear(x): return x["close"] < x["open"]

    b1, r1, uw1, lw1 = body(c1), rng(c1), uwick(c1), lwick(c1)
    b2, r2 = body(c2), rng(c2)
    b3, r3 = body(c3), rng(c3)

    # Single Candle
    if uw1 >= 2.0 * max(b1, r1 * 0.05) and lw1 <= r1 * 0.25:
        tags.append("Shooting Star")
    if lw1 >= 2.0 * max(b1, r1 * 0.05) and uw1 <= r1 * 0.25 and is_bear(c1):
        tags.append("Hanging Man")
    if b1 <= r1 * 0.12 and uw1 >= r1 * 0.60 and lw1 <= r1 * 0.15:
        tags.append("Gravestone Doji")
    if b1 >= r1 * 0.78 and is_bear(c1):
        tags.append("Bearish Marubozu")

    # Two Candle
    if is_bull(c2) and is_bear(c1) and c1["open"] >= c2["close"] and c1["close"] <= c2["open"]:
        tags.append("Bearish Engulfing")
    mid2 = (c2["open"] + c2["close"]) / 2.0
    if is_bull(c2) and is_bear(c1) and c1["open"] > c2["close"] and c1["close"] < mid2 and c1["close"] > c2["open"]:
        tags.append("Dark Cloud Cover")
    tol = c1["close"] * 0.0015
    if abs(c1["high"] - c2["high"]) <= tol and is_bull(c2) and is_bear(c1):
        tags.append("Tweezer Top")
    if is_bull(c2) and is_bear(c1) and c1["open"] <= c2["close"] and c1["close"] >= c2["open"]:
        tags.append("Bearish Harami")

    # Three Candle
    if is_bull(c3) and b3 >= r3 * 0.45 and b2 <= r2 * 0.35 and is_bear(c1) and c1["close"] < (c3["open"] + c3["close"]) / 2:
        tags.append("Evening Star")
    if is_bear(c3) and is_bear(c2) and is_bear(c1) and c1["close"] < c2["close"] < c3["close"] and b1 >= r1 * 0.5:
        tags.append("3 Black Crows")

    return tags


def has_bearish_smc(df):
    if len(df) < 35:
        return False, "None"
    last = df.iloc[-1]
    prev = df.iloc[-2]
    p2 = df.iloc[-3]
    sw_high = float(df["high"].iloc[-24:-2].max())
    sw_low = float(df["low"].iloc[-24:-2].min())
    tags = []

    if last["close"] < sw_low:
        tags.append("BOS/CHoCH")
    if last["high"] > sw_high and last["close"] < sw_high:
        tags.append("BSL Sweep")
    if p2["low"] > last["high"]:
        tags.append("FVG")
    avg_rng = (df["high"] - df["low"]).iloc[-15:-1].mean()
    if prev["close"] > prev["open"] and last["close"] < last["open"] and (last["open"] - last["close"]) > 1.1 * avg_rng:
        tags.append("OB")

    # Double Top / Bearish Pattern check
    h_vals = df["high"].iloc[-30:-1].values
    first_h = float(np.max(h_vals[:14]))
    second_h = float(np.max(h_vals[14:]))
    if abs(first_h - second_h) / max(first_h, 1e-12) < 0.006 and last["close"] < last["open"]:
        tags.append("DoubleTop")

    # Fibonacci 0.5 - 0.618 Golden Zone Rejection (Downtrend)
    rng_hl = max(sw_high - sw_low, 1e-12)
    fib_50 = sw_low + 0.50 * rng_hl
    fib_618 = sw_low + 0.618 * rng_hl
    if fib_50 * 0.995 <= last["high"] <= fib_618 * 1.005 and last["close"] < last["open"]:
        tags.append("Fib0.5-0.618")

    return (len(tags) > 0), ("+".join(tags) if tags else "None")


def has_bearish_rsi_divergence(df, rsi_series):
    if len(df) < 30:
        return False
    p_h = df["high"].iloc[-25:-1].values
    r_h = rsi_series.iloc[-25:-1].values
    if np.isnan(r_h).any():
        return False
    p1_idx = int(np.argmax(p_h[:12]))
    p2_idx = 12 + int(np.argmax(p_h[12:]))
    return (p_h[p2_idx] >= p_h[p1_idx] * 0.998) and (r_h[p2_idx] < r_h[p1_idx] - 2.0)


def get_tf_bias(df):
    c, v = df["close"], df["volume"]
    vwma20 = calc_vwma(c, v, 20)
    slope = linear_reg_slope(c, 20)
    med = (df["high"] + df["low"]) / 2
    ao = med.rolling(5).mean() - med.rolling(34).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()

    bull = sum([
        slope > 0,
        c.iloc[-1] > vwma20.iloc[-1],
        ao.iloc[-1] > 0,
        c.iloc[-1] > ema50.iloc[-1],
    ])
    bear = sum([
        slope < 0,
        c.iloc[-1] < vwma20.iloc[-1],
        ao.iloc[-1] < 0,
        c.iloc[-1] < ema50.iloc[-1],
    ])
    if bull >= 3:
        return 1
    if bear >= 3:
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


def analyze_top_strategy_sell(df):
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    x = float(c.iloc[-1])

    # ATR (14) for SL / Targets
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr_s = tr.ewm(alpha=1/14, adjust=False).mean()
    atr = float(atr_s.iloc[-1])
    if np.isnan(atr) or atr <= 0:
        return None

    # 1. VWMA (20) & Slope
    vwma20 = calc_vwma(c, v, 20)
    vwma_val, vwma_prev = float(vwma20.iloc[-1]), float(vwma20.iloc[-2])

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
    hh14, ll14 = h.rolling(14).max(), l.rolling(14).min()
    willr_now = float((-100 * (hh14 - c) / (hh14 - ll14).replace(0, np.nan)).iloc[-1])

    # 7. Rate of Change (ROC 10)
    roc = float(c.pct_change(10).iloc[-1] * 100)

    # 8. VWAP (rolling 48)
    vwap_now = float(((tp * v).rolling(48).sum() / v.rolling(48).sum().replace(0, np.nan)).iloc[-1])

    # 9. RSI (14) & Divergence
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rsi_s = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))
    rsi_now = float(rsi_s.iloc[-1])
    bear_div = has_bearish_rsi_divergence(df, rsi_s)

    # 10. ADX (14)
    plus_dm = (h - h.shift(1)).clip(lower=0)
    minus_dm = (l.shift(1) - l).clip(lower=0)
    plus_dm = np.where(plus_dm > minus_dm, plus_dm, 0.0)
    minus_dm = np.where(minus_dm > plus_dm, minus_dm, 0.0)
    tr14 = atr_s.replace(0, np.nan)
    pdi = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / tr14
    mdi = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / tr14
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx_now = float(dx.ewm(alpha=1/14, adjust=False).mean().iloc[-1])

    # 11. Volume Ratio & Price Action Levels
    vol_ma = float(v.rolling(20).mean().iloc[-1])
    vol_ratio = float(v.iloc[-1]) / vol_ma if vol_ma > 0 else 1.0
    support = float(l.iloc[-40:-1].min())
    resist = float(h.iloc[-40:-1].max())
    eq_level = (support + resist) / 2.0

    # 12. Bollinger Bands (20, 2)
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    bb_low = float((bb_mid - 2.0 * bb_std).iloc[-1])

    # 13. MACD (12, 26, 9)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    macd_now, macd_prev = float(macd.iloc[-1]), float(macd.iloc[-2])
    macd_sig_now = float(macd_sig.iloc[-1])

    # 14. EMA 20 / 50 / 200 Alignment
    ema20_now = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50_now = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
    ema200_now = float(c.ewm(span=200, adjust=False).mean().iloc[-1])

    # 15. SMC + Candlestick Confirmation
    smc_ok, smc_tags = has_bearish_smc(df)
    bear_candles = detect_bearish_candles(df)
    candle_txt = ", ".join(bear_candles[:2]) if bear_candles else "Bearish Close"

    # 18-Point Strict Bearish Checklist (NO BUY)
    sell_checks = [
        lr_slope < 0,                                            # 1. Linear Regression Downtrend
        x < vwma_val and vwma_val < vwma_prev,                   # 2. Falling VWMA Resistance
        -2.2 <= zscore <= 0.2,                                   # 3. Healthy Statistical Down-Move
        cci_now < -50 and cci_now < cci_prev,                    # 4. CCI Bearish Momentum
        ao_now < 0 and ao_now < ao_prev,                         # 5. Awesome Osc Accelerating Down
        -95 < willr_now < -50,                                   # 6. Williams %R Bear Zone
        roc < -0.2,                                              # 7. Negative Rate of Change
        vol_ratio >= 1.35,                                       # 8. Strong Selling Volume Spike
        x < vwap_now and (28 < rsi_now < 52),                    # 9. Below VWAP + Bearish RSI
        adx_now >= 20,                                           # 10. Strong Trend Strength (ADX >= 20)
        smc_ok,                                                  # 11. SMC (BOS/CHoCH/BSL/FVG/OB/Fib)
        (x < float(o.iloc[-1])) and ((x - support) > 1.5 * atr), # 12. Bearish Close + Room to Fall
        macd_now < macd_sig_now and macd_now < macd_prev,        # 13. MACD Bearish Confirmation
        x < ema20_now and ema20_now < ema50_now,                 # 14. EMA 20/50 Downtrend Alignment
        x < ema200_now,                                          # 15. Below EMA 200 (Long-term Bearish)
        len(bear_candles) > 0,                                   # 16. Confirmed Bearish Candle Pattern
        x > bb_low,                                              # 17. Not Oversold on BB Lower Band
        bear_div or x >= eq_level * 0.99,                        # 18. RSI Bear Divergence or Premium Zone
    ]

    sell_pct = (sum(sell_checks) / len(sell_checks)) * 100
    if sell_pct < MIN_CONFIDENCE_PCT:
        return None

    # Protected SL: max of 2.0x ATR OR recent swing high buffer
    sw_high = float(h.iloc[-10:-1].max())
    risk = max(sw_high + 0.3 * atr - x, atr * 2.0)

    return {
        "side": "SELL",
        "entry": x,
        "sl": x + risk,
        "targets": [x - m * risk for m in (1.5, 2.5, 3.5)],
        "support": support,
        "resist": resist,
        "match": sum(sell_checks),
        "count": len(sell_checks),
        "match_pct": round(sell_pct, 1),
        "candle": candle_txt,
        "setup": f"SMC:{smc_tags} | EMA20<50<200 | RSI:{rsi_now:.0f}{' (DIV)' if bear_div else ''} | ADX:{adx_now:.0f} | MACD↓ | Vol:{vol_ratio:.2f}x"
    }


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
        if btc_trend != -1:
            return "none"

        dfs = {}
        for tf_str, tf_m in [("1h", 60), ("15m", 15)]:
            df_tf = dcx_candles(pair, interval=tf_str, tf_min=tf_m, limit=250) if exch == "CoinDCX" else cs_candles(pair, tf_min=tf_m, limit=250)
            time.sleep(0.15)
            if df_tf is None:
                return "skip"
            dfs[tf_str] = df_tf

        df_30m = resample_ohlcv(dfs["15m"], "30min")
        if len(df_30m) < 50:
            return "skip"
        dfs["30m"] = df_30m

        df_4h = resample_ohlcv(dfs["1h"], "4h")
        if len(df_4h) < 50:
            return "skip"
        dfs["4h"] = df_4h

        biases = [get_tf_bias(dfs[tf_str]) for tf_str, _ in MTF_TIMEFRAMES]
        if not all(b == -1 for b in biases):
            return "none"

        df = dfs["15m"]
        value = (df["close"] * df["volume"]).iloc[-24:].sum()
        if value < (500000 if name.endswith("INR") else 6000):
            return "skip"

        sig = analyze_top_strategy_sell(df)
        if not sig:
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
    logging.info(f"BTC 1h Trend: {btc_txt} | Mode: A-to-Z SELL ONLY (18-Point Strict, 95%+)")

    if btc_trend != -1:
        logging.info("BTC 1h is not BEARISH — pausing SELL scan.")
        return

    now = time.time()
    results = []
    markets = dcx_markets()
    logging.info("CoinDCX A-to-Z coins selected: %d", len(markets))
    with ThreadPoolExecutor(3) as pool:
        results += list(pool.map(lambda m: scan(m, btc_trend), markets))
    if CS_KEY and CS_SECRET:
        try:
            cs = cs_markets()
            logging.info("CoinSwitch A-to-Z coins selected: %d", len(cs))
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

        send("\n".join([
            f"📊 <b>[BOT 2: A-to-Z QUANT + SMC + RETEST — SELL ONLY] ({s['match_pct']}%)</b>",
            f"🔴 <b>{s['exch']} {html.escape(s['name'])} — SELL</b>",
            f"📈 MTF: 4/4 (4h/1h/30m/15m) | BTC 1h: {btc_txt}",
            "(Spot: holding ho to niklo, Futures: Short | Risk 1–2% max)",
            f"💰 Entry: {p(s['entry'])}",
            f"🎯 T1 (1.5R — 50% book + SL→Entry): {p(s['targets'][0])}",
            f"🎯 T2 (2.5R): {p(s['targets'][1])}",
            f"🎯 T3 (3.5R): {p(s['targets'][2])}",
            f"🛡️ Protected SL (2.0x ATR/Swing): {p(s['sl'])}",
            f"🧱 Support: {p(s['support'])} | Resistance: {p(s['resist'])}",
            f"🕯️ Candle: {s['candle']}",
            f"📊 {s['match']}/{s['count']} Strict Strategy Checks Passed",
            f"📐 {s['setup']}",
            f"⏰ {TF_MIN} min candle"]))
        state["last_signals"][key] = now
        daily[today] = daily.get(today, 0) + 1
        sent_this_run += 1
        time.sleep(1)

    save_state(state)


if __name__ == "__main__":
    main()
