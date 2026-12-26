import os
import json
import time
import requests
import pandas as pd
import numpy as np
import ccxt
from datetime import datetime, timezone, timedelta

# ============================================================
# [BOT 1: A-to-Z BUY & SELL SNIPER PRO — MAX 2 SIGNALS/DAY]
# All Active Liquid CoinDCX USDT Coins | 4/4 MTF | Strict BTC 1H Filter
# S/R + Retest + Fakeout + Candlestick Strength + SMC + Top Indicators
# ============================================================

TELEGRAM_BOT_TOKEN = (os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN") or "9129289068:AAGZaRSJkVKZaijXTyOZOok0OCVdZCNjzxk").strip()
TELEGRAM_CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "8614440597").strip()

STATE_FILE = "crypto_az_state.json"
TIMEFRAME = "15m"
MTF_TIMEFRAMES = ["4h", "1h", "30m", "15m"]
BTC_FILTER_TF = "1h"

COOLDOWN_MINUTES = 240           # 4 ghante tak ek coin repeat nahi hoga
MAX_DAILY_SIGNALS = 2            # Din mein sirf 1 ya 2 ultra-confirm signals
MIN_24H_VOLUME_USDT = 1_000_000  # Fake/low-volume coins skip
MIN_CONFIDENCE_PCT = 95.0        # 95%+ strict confirmation
MIN_ADX = 20.0                   # Sideways/choppy market filter
MIN_VOL_RATIO = 1.35             # Volume spike >= 1.35x average

IST = timezone(timedelta(hours=5, minutes=30))
exchange = ccxt.kucoin({"enableRateLimit": True})


# ================= FETCH A-to-Z ACTIVE COINDCX USDT COINS =================
def get_all_coindcx_symbols():
    coindcx_bases = set()
    try:
        resp = requests.get("https://api.coindcx.com/exchange/v1/markets_details", timeout=10)
        if resp.status_code == 200:
            for item in resp.json():
                if item.get("base_currency_short_name") == "USDT" and item.get("status") == "active":
                    target = item.get("target_currency_short_name")
                    if target:
                        coindcx_bases.add(target.upper())
        print(f"CoinDCX active USDT coins found: {len(coindcx_bases)}")
    except Exception as e:
        print(f"CoinDCX API fallback: {e}")

    exchange.load_markets()
    tickers = exchange.fetch_tickers()

    selected = []
    for sym, t in tickers.items():
        if not sym.endswith("/USDT"):
            continue
        base = sym.split("/")[0].upper()
        if base in {"USDC", "FDUSD", "TUSD", "DAI", "BUSD", "USDD"} or base.endswith(("UP", "DOWN", "3L", "3S", "5L", "5S")):
            continue
        if coindcx_bases and base not in coindcx_bases:
            continue
        vol = t.get("quoteVolume") or 0
        if vol >= MIN_24H_VOLUME_USDT:
            selected.append((sym, vol))

    selected.sort(key=lambda x: x[1], reverse=True)
    symbols = [s for s, _ in selected]

    if not symbols:
        symbols = [
            "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT",
            "ADA/USDT", "DOGE/USDT", "AVAX/USDT", "LINK/USDT", "DOT/USDT",
            "SUI/USDT", "ARB/USDT", "OP/USDT", "APT/USDT", "INJ/USDT",
            "NEAR/USDT", "UNI/USDT", "LTC/USDT", "SHIB/USDT", "AAVE/USDT",
            "PAXG/USDT", "XAUT/USDT"
        ]
    print(f"Total A-to-Z liquid coins selected for scanning: {len(symbols)}")
    return symbols


# ================= STATE & TELEGRAM =================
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


def send_telegram(message):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(message)
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}
    try:
        r = requests.post(url, json=payload, timeout=10)
        if r.status_code != 200:
            print(f"Telegram API Error ({r.status_code}): {r.text}")
            return False
        print("Telegram alert sent!")
        return True
    except Exception as e:
        print(f"Telegram error: {e}")
        return False


# ================= TOP INDICATORS ENGINE =================
def wma(series, period):
    weights = np.arange(1, period + 1)
    return series.rolling(period).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)


def calc_hma(series, period=21):
    half = max(int(period / 2), 1)
    sqrt_p = max(int(np.sqrt(period)), 1)
    return wma(2 * wma(series, half) - wma(series, period), sqrt_p)


def calc_psar(high, low, af_start=0.02, af_step=0.02, af_max=0.2):
    n = len(high)
    psar = np.zeros(n)
    bull = True
    af = af_start
    ep = high.iloc[0]
    psar[0] = low.iloc[0]
    for i in range(1, n):
        psar[i] = psar[i - 1] + af * (ep - psar[i - 1])
        if bull:
            if low.iloc[i] < psar[i]:
                bull = False
                psar[i] = ep
                ep = low.iloc[i]
                af = af_start
            else:
                if high.iloc[i] > ep:
                    ep = high.iloc[i]
                    af = min(af + af_step, af_max)
        else:
            if high.iloc[i] > psar[i]:
                bull = True
                psar[i] = ep
                ep = high.iloc[i]
                af = af_start
            else:
                if low.iloc[i] < ep:
                    ep = low.iloc[i]
                    af = min(af + af_step, af_max)
    return pd.Series(psar, index=high.index)


def fetch_ohlcv(symbol, timeframe=TIMEFRAME, limit=220):
    bars = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(bars, columns=["timestamp", "open", "high", "low", "close", "volume"])
    h, l, c, v = df["high"], df["low"], df["close"], df["volume"]

    # 1. EMAs & HMA 21
    df["hma21"] = calc_hma(c, 21)
    df["ema50"] = c.ewm(span=50, adjust=False).mean()
    df["ema200"] = c.ewm(span=200, adjust=False).mean()

    # 2. Ichimoku Cloud (9, 26, 52)
    df["tenkan"] = (h.rolling(9).max() + l.rolling(9).min()) / 2
    df["kijun"] = (h.rolling(26).max() + l.rolling(26).min()) / 2
    df["senkou_a"] = ((df["tenkan"] + df["kijun"]) / 2).shift(26)
    df["senkou_b"] = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)

    # 3. ATR (14)
    tr = pd.concat([
        h - l,
        (h - c.shift()).abs(),
        (l - c.shift()).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()

    # 4. TTM Squeeze (Bollinger 20,2 vs Keltner 20,1.5)
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    bb_up = bb_mid + 2.0 * bb_std
    bb_dn = bb_mid - 2.0 * bb_std
    kc_mid = c.ewm(span=20, adjust=False).mean()
    kc_up = kc_mid + 1.5 * df["atr"]
    kc_dn = kc_mid - 1.5 * df["atr"]
    df["squeeze_on"] = (bb_dn > kc_dn) & (bb_up < kc_up)
    df["sqz_mom"] = c - ((h.rolling(20).max() + l.rolling(20).min()) / 2 + bb_mid) / 2

    # 5. Chaikin Money Flow (CMF 20)
    mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    mfv = mfm.fillna(0) * v
    df["cmf"] = mfv.rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)

    # 6. Money Flow Index (MFI 14)
    tp = (h + l + c) / 3
    raw_mf = tp * v
    pos_mf = np.where(tp > tp.shift(1), raw_mf, 0.0)
    neg_mf = np.where(tp < tp.shift(1), raw_mf, 0.0)
    pos_sum = pd.Series(pos_mf, index=df.index).rolling(14).sum()
    neg_sum = pd.Series(neg_mf, index=df.index).rolling(14).sum()
    df["mfi"] = 100 - (100 / (1 + pos_sum / neg_sum.replace(0, np.nan)))

    # 7. Donchian Channel & S/R Levels (20)
    df["don_high"] = h.rolling(20).max().shift(1)
    df["don_low"] = l.rolling(20).min().shift(1)

    # 8. Aroon (25)
    df["aroon_up"] = h.rolling(26).apply(lambda x: float(np.argmax(x)) / 25 * 100, raw=True)
    df["aroon_dn"] = l.rolling(26).apply(lambda x: float(np.argmin(x)) / 25 * 100, raw=True)

    # 9. TRIX (15)
    e1 = c.ewm(span=15, adjust=False).mean()
    e2 = e1.ewm(span=15, adjust=False).mean()
    e3 = e2.ewm(span=15, adjust=False).mean()
    df["trix"] = e3.pct_change() * 100

    # 10. Parabolic SAR
    df["psar"] = calc_psar(h, l)

    # 11. VWAP (rolling 48)
    df["vwap"] = (tp * v).rolling(48).sum() / v.rolling(48).sum().replace(0, np.nan)

    # 12. RSI (14)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    # 13. ADX (14)
    plus_dm = (h - h.shift(1)).clip(lower=0)
    minus_dm = (l.shift(1) - l).clip(lower=0)
    plus_dm = np.where(plus_dm > minus_dm, plus_dm, 0.0)
    minus_dm = np.where(minus_dm > plus_dm, minus_dm, 0.0)
    tr14 = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    pdi = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / tr14
    mdi = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / tr14
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=1/14, adjust=False).mean()

    # 14. Volume Ratio
    df["vol_ma"] = v.rolling(20).mean()
    df["vol_ratio"] = v / df["vol_ma"].replace(0, np.nan)

    return df


# ================= CANDLESTICK PATTERNS & STRENGTH (BUY / SELL) =================
def detect_candles(df):
    bull, bear = [], []
    if len(df) < 5:
        return bull, bear

    c1, c2, c3 = df.iloc[-2], df.iloc[-3], df.iloc[-4]

    def body(x): return abs(x["close"] - x["open"])
    def rng(x): return max(x["high"] - x["low"], 1e-12)
    def uwick(x): return x["high"] - max(x["open"], x["close"])
    def lwick(x): return min(x["open"], x["close"]) - x["low"]
    def is_bull(x): return x["close"] > x["open"]
    def is_bear(x): return x["close"] < x["open"]

    b1, r1, uw1, lw1 = body(c1), rng(c1), uwick(c1), lwick(c1)
    b2, r2, uw2, lw2 = body(c2), rng(c2), uwick(c2), lwick(c2)
    b3, r3 = body(c3), rng(c3)

    # Full-body Marubozu (Buyers/Sellers in full control)
    if b1 >= r1 * 0.78:
        if is_bull(c1): bull.append("Bullish Marubozu [BUY]")
        elif is_bear(c1): bear.append("Bearish Marubozu [SELL]")

    # Hammer / Pin Bar & Shooting Star (ICT Rejection Wick)
    if lw1 >= 2.0 * max(b1, r1 * 0.05) and uw1 <= r1 * 0.22:
        bull.append("Hammer / ICT Pin Bar [BUY]")
    if uw1 >= 2.0 * max(b1, r1 * 0.05) and lw1 <= r1 * 0.22:
        bear.append("Shooting Star [SELL]")

    # Double Pin Bar / Double Upper Wick
    if lw1 >= 1.8 * max(b1, r1 * 0.05) and lw2 >= 1.8 * max(b2, r2 * 0.05):
        bull.append("Double Pin Bar [BUY]")
    if uw1 >= 1.8 * max(b1, r1 * 0.05) and uw2 >= 1.8 * max(b2, r2 * 0.05):
        bear.append("Double Rejection Wick [SELL]")

    # Engulfing
    if is_bear(c2) and is_bull(c1) and c1["open"] <= c2["close"] and c1["close"] >= c2["open"]:
        bull.append("Bullish Engulfing [BUY]")
    if is_bull(c2) and is_bear(c1) and c1["open"] >= c2["close"] and c1["close"] <= c2["open"]:
        bear.append("Bearish Engulfing [SELL]")

    # Harami
    if is_bear(c2) and is_bull(c1) and c1["open"] >= c2["close"] and c1["close"] <= c2["open"]:
        bull.append("Bullish Harami [BUY]")
    if is_bull(c2) and is_bear(c1) and c1["open"] <= c2["close"] and c1["close"] >= c2["open"]:
        bear.append("Bearish Harami [SELL]")

    # Morning Star / Evening Star
    if is_bear(c3) and b3 >= r3 * 0.45 and b2 <= r2 * 0.35 and is_bull(c1) and c1["close"] > (c3["open"] + c3["close"]) / 2:
        bull.append("Morning Star [BUY]")
    if is_bull(c3) and b3 >= r3 * 0.45 and b2 <= r2 * 0.35 and is_bear(c1) and c1["close"] < (c3["open"] + c3["close"]) / 2:
        bear.append("Evening Star [SELL]")

    # Three White Soldiers / Three Black Crows
    if is_bull(c3) and is_bull(c2) and is_bull(c1) and c1["close"] > c2["close"] > c3["close"] and b1 >= r1 * 0.5:
        bull.append("Three White Soldiers [BUY]")
    if is_bear(c3) and is_bear(c2) and is_bear(c1) and c1["close"] < c2["close"] < c3["close"] and b1 >= r1 * 0.5:
        bear.append("Three Black Crows [SELL]")

    return bull, bear


# ================= SMC + S/R RETEST + FAKEOUT SWEEP ENGINE =================
def analyze_smc_sr(df):
    bull_tags, bear_tags = [], []
    if len(df) < 35:
        return bull_tags, bear_tags

    last = df.iloc[-2]
    prev = df.iloc[-3]
    p2 = df.iloc[-4]
    sw_high = df["high"].iloc[-22:-3].max()
    sw_low = df["low"].iloc[-22:-3].min()

    # BOS / MSS
    if last["close"] > sw_high:
        bull_tags.append("BOS/MSS")
    if last["close"] < sw_low:
        bear_tags.append("BOS/MSS")

    # Fakeout / Liquidity Sweep (SSL / BSL)
    if last["low"] < sw_low and last["close"] > sw_low:
        bull_tags.append("SSL Fakeout Sweep")
    if last["high"] > sw_high and last["close"] < sw_high:
        bear_tags.append("BSL Fakeout Sweep")

    # FVG (Fair Value Gap)
    if p2["high"] < last["low"]:
        bull_tags.append("FVG")
    if p2["low"] > last["high"]:
        bear_tags.append("FVG")

    # Order Block (OB)
    avg_rng = (df["high"] - df["low"]).iloc[-15:-2].mean()
    if prev["close"] < prev["open"] and last["close"] > last["open"] and (last["close"] - last["open"]) > 1.1 * avg_rng:
        bull_tags.append("Bullish OB")
    if prev["close"] > prev["open"] and last["close"] < last["open"] and (last["open"] - last["close"]) > 1.1 * avg_rng:
        bear_tags.append("Bearish OB")

    # Support / Resistance Retest + Rejection
    sup = float(last["don_low"])
    res = float(last["don_high"])
    if last["low"] <= sup * 1.005 and last["close"] > sup and last["close"] > last["open"]:
        bull_tags.append("Support Retest")
    if last["high"] >= res * 0.995 and last["close"] < res and last["close"] < last["open"]:
        bear_tags.append("Resistance Retest")

    # Falling Wedge / Double Top check on last 30 bars
    win = df.iloc[-30:-1]
    h_vals = win["high"].values
    l_vals = win["low"].values
    x = np.arange(len(win))
    h_slope = np.polyfit(x, h_vals, 1)[0]
    l_slope = np.polyfit(x, l_vals, 1)[0]
    if h_slope < 0 and l_slope < 0 and h_slope < l_slope and last["close"] > prev["high"]:
        bull_tags.append("Falling Wedge Breakout")
    first_h = float(np.max(h_vals[:14]))
    second_h = float(np.max(h_vals[14:]))
    if abs(first_h - second_h) / max(first_h, 1e-12) < 0.006 and last["close"] < last["open"]:
        bear_tags.append("Double Top")

    return bull_tags, bear_tags


# ================= MTF BIAS & BTC 1H FILTER =================
def get_tf_bias(df):
    c = df.iloc[-2]
    p = df.iloc[-3]
    bull = sum([
        c["tenkan"] > c["kijun"],
        c["close"] > c["hma21"],
        c["hma21"] > p["hma21"],
        c["close"] > c["ema50"],
    ])
    bear = sum([
        c["tenkan"] < c["kijun"],
        c["close"] < c["hma21"],
        c["hma21"] < p["hma21"],
        c["close"] < c["ema50"],
    ])
    if bull >= 3:
        return 1
    if bear >= 3:
        return -1
    return 0


def get_btc_1h_trend():
    try:
        df = fetch_ohlcv("BTC/USDT", BTC_FILTER_TF, limit=120)
        return get_tf_bias(df)
    except Exception as e:
        print(f"BTC 1h filter error: {e}")
        return 0


# ================= SCANNER (STRICT 2-SIDE: BTC 1H GATED) =================
def scan_symbol(symbol, state, btc_trend):
    today = datetime.now(IST).strftime("%Y-%m-%d")
    daily = state.setdefault("daily", {})
    if daily.get(today, 0) >= MAX_DAILY_SIGNALS:
        return

    now = time.time()
    if (now - state["last_signals"].get(symbol, 0)) < COOLDOWN_MINUTES * 60:
        return

    if btc_trend == 0:
        return

    dfs = {}
    for tf in MTF_TIMEFRAMES:
        dfs[tf] = fetch_ohlcv(symbol, tf, limit=220 if tf == TIMEFRAME else 120)
        time.sleep(0.1)

    mtf_biases = [get_tf_bias(dfs[tf]) for tf in MTF_TIMEFRAMES]

    # Strict MTF + BTC 1H Alignment
    if btc_trend == 1 and all(b == 1 for b in mtf_biases):
        is_long = True
    elif btc_trend == -1 and all(b == -1 for b in mtf_biases):
        is_long = False
    else:
        return

    df = dfs[TIMEFRAME]
    c = df.iloc[-2]
    p = df.iloc[-3]

    price = float(c["close"])
    atr = float(c["atr"])
    if np.isnan(atr) or atr <= 0:
        return

    cloud_top = max(float(c["senkou_a"]), float(c["senkou_b"]))
    cloud_bot = min(float(c["senkou_a"]), float(c["senkou_b"]))
    recent_squeeze = bool(df["squeeze_on"].iloc[-6:-1].any())

    bull_cd, bear_cd = detect_candles(df)
    smc_bull, smc_bear = analyze_smc_sr(df)

    # Compulsory Candlestick + SMC/SR confirmation
    if is_long and not (bull_cd and smc_bull):
        return
    if (not is_long) and not (bear_cd and smc_bear):
        return

    if is_long:
        checks = [
            price > cloud_top,                                       # 1. Ichimoku Cloud Breakout
            c["tenkan"] > c["kijun"],                                # 2. TK Bullish Cross
            c["hma21"] > p["hma21"] and price > c["hma21"],          # 3. HMA21 Rising
            c["sqz_mom"] > 0 and c["sqz_mom"] > p["sqz_mom"],        # 4. TTM Squeeze Momentum Up
            c["cmf"] > 0.04,                                         # 5. Smart Money Inflow
            50 < c["mfi"] < 80,                                      # 6. MFI Buying Strength
            c["aroon_up"] > c["aroon_dn"] and c["aroon_up"] >= 60,   # 7. Aroon Up
            c["trix"] > p["trix"],                                   # 8. TRIX Up
            price > c["psar"],                                       # 9. PSAR Bullish
            price > c["ema200"] or recent_squeeze,                   # 10. EMA200 Trend / Squeeze
            price > c["vwap"] and (48 < c["rsi"] < 72),              # 11. Above VWAP + RSI
            len(smc_bull) > 0,                                       # 12. SMC / S/R Retest / Fakeout
            len(bull_cd) > 0,                                        # 13. Bullish Candle Pattern
            c["adx"] >= MIN_ADX and c["vol_ratio"] >= MIN_VOL_RATIO, # 14. ADX + Volume Spike
        ]
        score_pct = (sum(checks) / len(checks)) * 100
        if score_pct < MIN_CONFIDENCE_PCT:
            return
        side_hdr = f"🟢 <b>[BOT 1: STRONG BUY SNIPER] ({score_pct:.0f}%)</b>"
        btc_txt = "BULLISH 🟢"
        candle_txt = ", ".join(bull_cd[:2])
        smc_txt = " + ".join(smc_bull[:3])
        risk = atr * 2.5
        sl = price - risk
        t1, t2, t3 = price + risk * 1.5, price + risk * 2.5, price + risk * 3.5
    else:
        checks = [
            price < cloud_bot,                                       # 1. Ichimoku Cloud Breakdown
            c["tenkan"] < c["kijun"],                                # 2. TK Bearish Cross
            c["hma21"] < p["hma21"] and price < c["hma21"],          # 3. HMA21 Falling
            c["sqz_mom"] < 0 and c["sqz_mom"] < p["sqz_mom"],        # 4. TTM Squeeze Momentum Down
            c["cmf"] < -0.04,                                        # 5. Smart Money Outflow
            20 < c["mfi"] < 50,                                      # 6. MFI Selling Strength
            c["aroon_dn"] > c["aroon_up"] and c["aroon_dn"] >= 60,   # 7. Aroon Down
            c["trix"] < p["trix"],                                   # 8. TRIX Down
            price < c["psar"],                                       # 9. PSAR Bearish
            price < c["ema200"] or recent_squeeze,                   # 10. EMA200 Trend / Squeeze
            price < c["vwap"] and (28 < c["rsi"] < 52),              # 11. Below VWAP + RSI
            len(smc_bear) > 0,                                       # 12. SMC / S/R Retest / Fakeout
            len(bear_cd) > 0,                                        # 13. Bearish Candle Pattern
            c["adx"] >= MIN_ADX and c["vol_ratio"] >= MIN_VOL_RATIO, # 14. ADX + Volume Spike
        ]
        score_pct = (sum(checks) / len(checks)) * 100
        if score_pct < MIN_CONFIDENCE_PCT:
            return
        side_hdr = f"🔴 <b>[BOT 1: STRONG SELL SNIPER] ({score_pct:.0f}%)</b>"
        btc_txt = "BEARISH 🔴"
        candle_txt = ", ".join(bear_cd[:2])
        smc_txt = " + ".join(smc_bear[:3])
        risk = atr * 2.5
        sl = price + risk
        t1, t2, t3 = price - risk * 1.5, price - risk * 2.5, price - risk * 3.5

    pair_lbl = f"{symbol} (GOLD)" if symbol in ("PAXG/USDT", "XAUT/USDT") else symbol
    sup_val, res_val = float(c["don_low"]), float(c["don_high"])

    msg = (
        f"{side_hdr}\n"
        f"<b>Pair:</b> {pair_lbl} | <b>MTF:</b> 4/4 (4h/1h/30m/15m)\n"
        f"<b>BTC 1h Filter:</b> {btc_txt}\n"
        f"<b>Candle Pattern:</b> {candle_txt}\n"
        f"<b>SMC / S&amp;R / Retest:</b> {smc_txt}\n"
        f"<b>S/R Zone:</b> Sup <code>{sup_val:.6g}</code> | Res <code>{res_val:.6g}</code>\n"
        f"<b>RSI:</b> {c['rsi']:.1f} | <b>ADX:</b> {c['adx']:.1f} | <b>Vol:</b> {c['vol_ratio']:.2f}x\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📍 <b>Entry:</b> <code>{price:.6g}</code>\n"
        f"🛑 <b>SL (2.5x ATR):</b> <code>{sl:.6g}</code>\n"
        f"🎯 <b>T1 (1.5R - Move SL to BE):</b> <code>{t1:.6g}</code>\n"
        f"🎯 <b>T2 (2.5R):</b> <code>{t2:.6g}</code>\n"
        f"🎯 <b>T3 (3.5R):</b> <code>{t3:.6g}</code>\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"<i>Sniper #{daily.get(today, 0)+1}/{MAX_DAILY_SIGNALS} | Risk 1–2% | 2x–3x Isolated</i>"
    )
    if send_telegram(msg):
        state["last_signals"][symbol] = now
        daily[today] = daily.get(today, 0) + 1


def main():
    print(f"[{datetime.now(IST)}] Scanning A-to-Z CoinDCX Liquid Coins (Bot 1 - SNIPER 2-SIDE)...")
    btc_trend = get_btc_1h_trend()
    print(f"BTC 1h Trend: {btc_trend} (1=BULL, -1=BEAR, 0=NEUTRAL)")
    if btc_trend == 0:
        print("BTC 1h is NEUTRAL — pausing scan to avoid fakeouts.")
        return
    symbols = get_all_coindcx_symbols()
    state = load_state()
    for sym in symbols:
        try:
            scan_symbol(sym, state, btc_trend)
            time.sleep(0.25)
        except Exception as e:
            print(f"Error scanning {sym}: {e}")
    save_state(state)


if __name__ == "__main__":
    main()
