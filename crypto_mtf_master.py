import os
import json
import time
import logging
from datetime import datetime, timezone, timedelta
import requests
import pandas as pd
import numpy as np
import ccxt

# ==========================================================
# [BOT 4: MTF MASTER PRO - SNIPER FINAL v2]
# Max 6 Signals/Day | 4/4 MTF + EMA200 + BB + SMC + Chart Patterns + Retest
# ==========================================================
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "9129289068:AAGZaRSJkVKZaijXTyOZOok0OCVdZCNjzxk").strip()
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID", "8614440597").strip()
EXCHANGE_NAME      = os.getenv("EXCHANGE_NAME", "kucoin").lower()  # kucoin / okx / binance
STATE_FILE         = "mtf_master_state.json"

# --- SNIPER RISK & DAILY LIMIT ---
MAX_DAILY_SIGNALS  = 6          # Din mein max 6 top setups
COOLDOWN_MINUTES   = 120        # Same coin par 2 ghante cooldown
MIN_CONFIDENCE     = 95         # Strict filter (95+ ONLY)
SL_ATR_MULT        = 2.5        # Wider SL protection (fake wick se bachaav)
TP_R_MULTS         = (1.5, 2.5, 3.5)
MIN_VOL_SPIKE      = 1.50       # Volume spike >= 1.5x average

# --- INR P&L ESTIMATE SETTINGS ---
CAPITAL_INR        = 10000      # ₹ Margin per trade
LEVERAGE           = 3          # 2x ya 3x isolated recommended

# --- TOP COINS + GOLD (PAXG/USDT) ---
TOP_COINS = [
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT",
    "ADA/USDT", "AVAX/USDT", "LINK/USDT", "DOT/USDT", "NEAR/USDT",
    "LTC/USDT", "ATOM/USDT", "UNI/USDT", "INJ/USDT", "SUI/USDT",
    "ARB/USDT", "OP/USDT", "ETC/USDT", "RUNE/USDT", "PAXG/USDT"  # PAXG/USDT = GOLD
]

IST = timezone(timedelta(hours=5, minutes=30))


# ==========================================================
# STATE & TELEGRAM HELPERS
# ==========================================================
def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"date": "", "sent_today": 0, "cooldowns": {}}

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

def send_telegram(msg: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logging.warning("Telegram credentials missing! Printing signal:\n%s", msg)
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "HTML"}
    try:
        r = requests.post(url, json=payload, timeout=15)
        if r.status_code == 200:
            return True
        logging.error("Telegram error %s: %s", r.status_code, r.text)
    except Exception as e:
        logging.error("Telegram exception: %s", e)
    return False


# ==========================================================
# EXCHANGE & DATA FETCH
# ==========================================================
def init_exchange():
    ex_cls = getattr(ccxt, EXCHANGE_NAME, ccxt.kucoin)
    return ex_cls({"enableRateLimit": True, "timeout": 15000})

def fetch_df(ex, symbol, timeframe, limit=220):
    try:
        ohlcv = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        if not ohlcv or len(ohlcv) < 60:
            return None
        df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "volume"])
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
        return df
    except Exception as e:
        logging.debug("Fetch failed %s %s: %s", symbol, timeframe, e)
        return None


# ==========================================================
# CORE INDICATORS (EMA 9/10/15/21/50/200, BB, VWAP, RSI, MACD, ADX, ATR, VOL)
# ==========================================================
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]

    df["ema9"]   = c.ewm(span=9, adjust=False).mean()
    df["ema10"]  = c.ewm(span=10, adjust=False).mean()
    df["ema15"]  = c.ewm(span=15, adjust=False).mean()
    df["ema21"]  = c.ewm(span=21, adjust=False).mean()
    df["ema50"]  = c.ewm(span=50, adjust=False).mean()
    df["ema200"] = c.ewm(span=200, adjust=False).mean()

    # Bollinger Bands (20, 2)
    df["bb_mid"]   = c.rolling(20).mean()
    bb_std         = c.rolling(20).std()
    df["bb_upper"] = df["bb_mid"] + 2.0 * bb_std
    df["bb_lower"] = df["bb_mid"] - 2.0 * bb_std

    tr = pd.concat([
        h - l,
        (h - c.shift(1)).abs(),
        (l - c.shift(1)).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_sig"] = df["macd"].ewm(span=9, adjust=False).mean()

    plus_dm = (h - h.shift(1)).clip(lower=0)
    minus_dm = (l.shift(1) - l).clip(lower=0)
    plus_dm = np.where(plus_dm > minus_dm, plus_dm, 0.0)
    minus_dm = np.where(minus_dm > plus_dm, minus_dm, 0.0)
    tr14 = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    pdi = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / tr14
    mdi = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / tr14
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=1/14, adjust=False).mean()

    tp = (h + l + c) / 3.0
    df["vwap"] = (tp * v).rolling(48).sum() / v.rolling(48).sum().replace(0, np.nan)

    df["vol_ma"] = v.rolling(20).mean()
    df["vol_ratio"] = v / df["vol_ma"].replace(0, np.nan)

    df["res20"] = h.shift(1).rolling(20).max()
    df["sup20"] = l.shift(1).rolling(20).min()

    return df


# ==========================================================
# ALL CANDLESTICK PATTERNS (EXACT NAME + BUY / SELL TAG)
# ==========================================================
def detect_candlesticks(df: pd.DataFrame):
    bull, bear, neutral = [], [], []
    if len(df) < 5:
        return bull, bear, neutral

    c1, c2, c3 = df.iloc[-2], df.iloc[-3], df.iloc[-4]

    def body(x): return abs(x["close"] - x["open"])
    def rng(x):  return max(x["high"] - x["low"], 1e-12)
    def uwick(x): return x["high"] - max(x["open"], x["close"])
    def lwick(x): return min(x["open"], x["close"]) - x["low"]
    def is_bull(x): return x["close"] > x["open"]
    def is_bear(x): return x["close"] < x["open"]

    b1, r1, uw1, lw1 = body(c1), rng(c1), uwick(c1), lwick(c1)
    b2, r2, uw2, lw2 = body(c2), rng(c2), uwick(c2), lwick(c2)
    b3, r3 = body(c3), rng(c3)

    # Neutral
    if b1 <= r1 * 0.12:
        if lw1 >= r1 * 0.60 and uw1 <= r1 * 0.15:
            bull.append("Dragonfly Doji [BUY]")
        elif uw1 >= r1 * 0.60 and lw1 <= r1 * 0.15:
            bear.append("Gravestone Doji [SELL]")
        else:
            neutral.append("Doji [WAIT]")
    elif b1 <= r1 * 0.25 and uw1 >= r1 * 0.30 and lw1 >= r1 * 0.30:
        neutral.append("Spinning Top [WAIT]")

    # Single Candle & Pin Bar
    if lw1 >= 2.0 * max(b1, r1 * 0.05) and uw1 <= r1 * 0.20:
        bull.append("Hammer / Pin Bar [BUY]")
        if is_bear(c1) and c1["close"] > c2["high"] * 0.995:
            bear.append("Hanging Man [SELL]")
    if uw1 >= 2.0 * max(b1, r1 * 0.05) and lw1 <= r1 * 0.20:
        bear.append("Shooting Star [SELL]")
        if is_bull(c1) and c1["low"] < c2["low"] * 1.005:
            bull.append("Inverted Hammer [BUY]")

    # Double Pin Bar (Demand Rejection)
    if (lw1 >= 1.8 * max(b1, r1 * 0.05)) and (lw2 >= 1.8 * max(b2, r2 * 0.05)):
        bull.append("Double Pin Bar [BUY]")
    if (uw1 >= 1.8 * max(b1, r1 * 0.05)) and (uw2 >= 1.8 * max(b2, r2 * 0.05)):
        bear.append("Double Upper Wick [SELL]")

    if b1 >= r1 * 0.80:
        if is_bull(c1): bull.append("Bullish Marubozu [BUY]")
        elif is_bear(c1): bear.append("Bearish Marubozu [SELL]")

    if is_bull(c1) and lw1 <= r1 * 0.05 and b1 >= r1 * 0.65:
        bull.append("Bullish Belt Hold [BUY]")
    if is_bear(c1) and uw1 <= r1 * 0.05 and b1 >= r1 * 0.65:
        bear.append("Bearish Belt Hold [SELL]")

    # Two Candle
    if is_bear(c2) and is_bull(c1) and c1["open"] <= c2["close"] and c1["close"] >= c2["open"]:
        bull.append("Bullish Engulfing [BUY]")
    if is_bull(c2) and is_bear(c1) and c1["open"] >= c2["close"] and c1["close"] <= c2["open"]:
        bear.append("Bearish Engulfing [SELL]")

    if is_bear(c2) and is_bull(c1) and c1["open"] >= c2["close"] and c1["close"] <= c2["open"]:
        bull.append("Bullish Harami [BUY]")
    if is_bull(c2) and is_bear(c1) and c1["open"] <= c2["close"] and c1["close"] >= c2["open"]:
        bear.append("Bearish Harami [SELL]")

    mid2 = (c2["open"] + c2["close"]) / 2.0
    if is_bear(c2) and is_bull(c1) and c1["open"] < c2["close"] and c1["close"] > mid2 and c1["close"] < c2["open"]:
        bull.append("Piercing Line [BUY]")
    if is_bull(c2) and is_bear(c1) and c1["open"] > c2["close"] and c1["close"] < mid2 and c1["close"] > c2["open"]:
        bear.append("Dark Cloud Cover [SELL]")

    tol = c1["close"] * 0.0015
    if abs(c1["low"] - c2["low"]) <= tol and is_bear(c2) and is_bull(c1):
        bull.append("Tweezer Bottom [BUY]")
    if abs(c1["high"] - c2["high"]) <= tol and is_bull(c2) and is_bear(c1):
        bear.append("Tweezer Top [SELL]")

    if is_bear(c2) and is_bull(c1) and b1 >= r1 * 0.65 and c1["open"] > c2["open"]:
        bull.append("Bullish Kicker [BUY]")
    if is_bull(c2) and is_bear(c1) and b1 >= r1 * 0.65 and c1["open"] < c2["open"]:
        bear.append("Bearish Kicker [SELL]")

    # Three Candle
    if is_bear(c3) and b3 >= r3 * 0.5 and b2 <= r2 * 0.35 and is_bull(c1) and c1["close"] > (c3["open"] + c3["close"]) / 2:
        if c1["close"] > c3["high"]:
            bull.append("Morning Star Power [BUY]")
        else:
            bull.append("Morning Star [BUY]")
    if is_bull(c3) and b3 >= r3 * 0.5 and b2 <= r2 * 0.35 and is_bear(c1) and c1["close"] < (c3["open"] + c3["close"]) / 2:
        bear.append("Evening Star [SELL]")

    if is_bull(c3) and is_bull(c2) and is_bull(c1) and c1["close"] > c2["close"] > c3["close"] and b1 >= r1 * 0.55 and b2 >= r2 * 0.55:
        bull.append("Three White Soldiers [BUY]")
    if is_bear(c3) and is_bear(c2) and is_bear(c1) and c1["close"] < c2["close"] < c3["close"] and b1 >= r1 * 0.55 and b2 >= r2 * 0.55:
        bear.append("Three Black Crows [SELL]")

    if is_bear(c3) and is_bull(c2) and c2["open"] >= c3["close"] and c2["close"] <= c3["open"] and is_bull(c1) and c1["close"] > c3["open"]:
        bull.append("Three Inside Up [BUY]")
    if is_bull(c3) and is_bear(c2) and c2["open"] <= c3["close"] and c2["close"] >= c3["open"] and is_bear(c1) and c1["close"] < c3["open"]:
        bear.append("Three Inside Down [SELL]")

    return bull, bear, neutral


# ==========================================================
# CHART PATTERNS & RETEST ENGINE (TRIANGLES, CHANNELS, DOUBLE TOP/BOT)
# ==========================================================
def detect_chart_patterns(df: pd.DataFrame):
    cp_bull, cp_bear = [], []
    if len(df) < 35:
        return cp_bull, cp_bear

    win = df.iloc[-30:-1]
    h = win["high"].values
    l = win["low"].values
    x = np.arange(len(win))
    last = df.iloc[-2]

    h_slope = np.polyfit(x, h, 1)[0]
    l_slope = np.polyfit(x, l, 1)[0]
    avg_p = max(float(np.mean(win["close"].values)), 1e-12)
    flat_tol = avg_p * 0.0002

    # Channels & Triangles
    if h_slope < -flat_tol and l_slope > flat_tol:
        if last["close"] > h[-2]:
            cp_bull.append("Symmetrical Triangle Breakout [BUY]")
        elif last["close"] < l[-2]:
            cp_bear.append("Symmetrical Triangle Breakdown [SELL]")
    elif abs(h_slope) <= flat_tol and l_slope > flat_tol and last["close"] > np.max(h[:-2]):
        cp_bull.append("Ascending Triangle Breakout [BUY]")
    elif h_slope < -flat_tol and abs(l_slope) <= flat_tol and last["close"] < np.min(l[:-2]):
        cp_bear.append("Descending Triangle Breakdown [SELL]")
    elif h_slope > flat_tol and l_slope > flat_tol:
        cp_bull.append("Ascending Channel [BUY]")
    elif h_slope < -flat_tol and l_slope < -flat_tol:
        cp_bear.append("Descending / Bearish Channel [SELL]")

    # Double Top / Double Bottom
    first_h = float(np.max(h[:14]))
    second_h = float(np.max(h[14:]))
    first_l = float(np.min(l[:14]))
    second_l = float(np.min(l[14:]))
    if abs(first_h - second_h) / first_h < 0.006 and last["close"] < last["open"]:
        cp_bear.append("Double Top [SELL]")
    if abs(first_l - second_l) / first_l < 0.006 and last["close"] > last["open"]:
        cp_bull.append("Double Bottom [BUY]")

    # Previous High / Low Retest + Wick Rejection
    sup_ref = float(last["sup20"])
    res_ref = float(last["res20"])
    if last["low"] <= sup_ref * 1.004 and last["close"] > sup_ref and last["close"] > last["open"]:
        cp_bull.append("Support Retest + Bounce [BUY]")
    if last["high"] >= res_ref * 0.996 and last["close"] < res_ref and last["close"] < last["open"]:
        cp_bear.append("Resistance Retest + Rejection [SELL]")

    return cp_bull, cp_bear


# ==========================================================
# SMC ENGINE (BOS, MSS, FVG, OB, LIQUIDITY SWEEP, CRT/TBS, FIB)
# ==========================================================
def analyze_smc(df: pd.DataFrame):
    tags_bull, tags_bear = [], []
    if len(df) < 30:
        return tags_bull, tags_bear

    last = df.iloc[-2]
    prev = df.iloc[-3]
    p2   = df.iloc[-4]
    sw_high = df["high"].iloc[-22:-3].max()
    sw_low  = df["low"].iloc[-22:-3].min()

    if last["close"] > sw_high:
        tags_bull.append("Bullish BOS / MSS")
    if last["close"] < sw_low:
        tags_bear.append("Bearish BOS / MSS")

    if last["low"] < sw_low and last["close"] > sw_low:
        tags_bull.append("SSL Sweep / TBS [BUY]")
    if last["high"] > sw_high and last["close"] < sw_high:
        tags_bear.append("BSL Sweep / TBS [SELL]")

    if p2["high"] < last["low"]:
        tags_bull.append("Bullish FVG / Gap")
    if p2["low"] > last["high"]:
        tags_bear.append("Bearish FVG / Gap")

    avg_rng = (df["high"] - df["low"]).iloc[-15:-2].mean()
    if prev["close"] < prev["open"] and last["close"] > last["open"] and (last["close"] - last["open"]) > 1.2 * avg_rng:
        tags_bull.append("Bullish OB / Demand")
    if prev["close"] > prev["open"] and last["close"] < last["open"] and (last["open"] - last["close"]) > 1.2 * avg_rng:
        tags_bear.append("Bearish OB / Supply")

    rng_hl = max(sw_high - sw_low, 1e-12)
    fib_618_bull = sw_high - 0.618 * rng_hl
    fib_618_bear = sw_low + 0.618 * rng_hl
    if abs(last["close"] - fib_618_bull) / last["close"] < 0.008 and last["close"] > last["open"]:
        tags_bull.append("Fib 61.8% Support")
    if abs(last["close"] - fib_618_bear) / last["close"] < 0.008 and last["close"] < last["open"]:
        tags_bear.append("Fib 61.8% Resistance")

    return tags_bull, tags_bear


# ==========================================================
# MULTI-TIMEFRAME TREND CHECK (4h / 1h / 30m / 15m)
# ==========================================================
def get_tf_bias(df: pd.DataFrame) -> int:
    last = df.iloc[-2]
    bull_pts = (
        int(last["ema9"] > last["ema15"]) +
        int(last["ema10"] > last["ema21"]) +
        int(last["close"] > last["ema50"]) +
        int(last["close"] > last["ema200"]) +
        int(last["close"] > last["vwap"])
    )
    if bull_pts >= 4: return 1
    if bull_pts <= 1: return -1
    return 0


def analyze_symbol(ex, sym: str, btc_trend: int):
    tfs = ["4h", "1h", "30m", "15m", "5m"]
    dfs = {}
    for tf in tfs:
        d = fetch_df(ex, sym, tf, limit=220)
        if d is None:
            return None
        dfs[tf] = add_indicators(d)

    biases = {tf: get_tf_bias(dfs[tf]) for tf in ["4h", "1h", "30m", "15m"]}
    bull_align = sum(1 for v in biases.values() if v == 1)
    bear_align = sum(1 for v in biases.values() if v == -1)

    # SNIPER RULE: 4/4 Full MTF Alignment
    if bull_align == 4:
        is_long = True
        align_score = 4
    elif bear_align == 4:
        is_long = False
        align_score = 4
    else:
        return None

    # BTC Trend Filter (skip for BTC and GOLD/PAXG)
    if sym not in ("BTC/USDT", "PAXG/USDT"):
        if is_long and btc_trend == -1:
            return None
        if (not is_long) and btc_trend == 1:
            return None

    d5 = dfs["5m"]
    d15 = dfs["15m"]
    last = d5.iloc[-2]
    last15 = d15.iloc[-2]

    # Choppy Market & Volume Filter
    if last["adx"] < 20 or last["vol_ratio"] < MIN_VOL_SPIKE:
        return None

    # Avoid buying directly into overbought BB upper / RSI >= 70 (and vice versa)
    if is_long and (last["rsi"] >= 70 or last["close"] >= last["bb_upper"]):
        return None
    if (not is_long) and (last["rsi"] <= 30 or last["close"] <= last["bb_lower"]):
        return None

    bull_cd, bear_cd, neut_cd = detect_candlesticks(d5)
    smc_bull, smc_bear = analyze_smc(d5)
    cp_bull, cp_bear = detect_chart_patterns(d15)

    # SNIPER RULE: Candlestick + SMC dono compulsory
    if is_long and not (bull_cd and smc_bull):
        return None
    if (not is_long) and not (bear_cd and smc_bear):
        return None

    rec = d5.iloc[-11:-1]
    buy_vol = rec.loc[rec["close"] >= rec["open"], "volume"].sum()
    tot_vol = max(rec["volume"].sum(), 1e-12)
    buy_pct = round(100 * buy_vol / tot_vol, 1)
    sell_pct = round(100 - buy_pct, 1)

    score = 50 + align_score * 6  # 74 base from 4/4 MTF
    if is_long:
        if last["ema9"] > last["ema21"] and last["close"] > last["ema200"] and last["close"] > last["vwap"]: score += 6
        if 45 < last["rsi"] < 68: score += 4
        if last["macd"] > last["macd_sig"]: score += 4
        if bull_cd: score += 5
        if smc_bull: score += 5
        if cp_bull: score += 4
        if buy_pct >= 55: score += 3
        patterns_str = ", ".join(bull_cd[:2])
        smc_str = ", ".join(smc_bull[:2])
        cp_str = ", ".join(cp_bull[:2]) if cp_bull else "Trend Pullback"
    else:
        if last["ema9"] < last["ema21"] and last["close"] < last["ema200"] and last["close"] < last["vwap"]: score += 6
        if 32 < last["rsi"] < 55: score += 4
        if last["macd"] < last["macd_sig"]: score += 4
        if bear_cd: score += 5
        if smc_bear: score += 5
        if cp_bear: score += 4
        if sell_pct >= 55: score += 3
        patterns_str = ", ".join(bear_cd[:2])
        smc_str = ", ".join(smc_bear[:2])
        cp_str = ", ".join(cp_bear[:2]) if cp_bear else "Trend Retest"

    confidence = min(int(score), 99)
    if confidence < MIN_CONFIDENCE:
        return None

    entry = float(last["close"])
    atr   = float(last["atr"])
    # Protected SL: max of ATR*2.5 OR swing/EMA50 buffer on 15m
    sw_low15 = float(d15["low"].iloc[-12:-1].min())
    sw_high15 = float(d15["high"].iloc[-12:-1].max())
    if is_long:
        sl_struct = min(sw_low15, float(last15["ema50"])) - (0.3 * float(last15["atr"]))
        sl = min(entry - atr * SL_ATR_MULT, sl_struct)
        risk = max(entry - sl, atr * SL_ATR_MULT)
        sl = entry - risk
        tp1, tp2, tp3 = entry + risk * TP_R_MULTS[0], entry + risk * TP_R_MULTS[1], entry + risk * TP_R_MULTS[2]
        side = "BUY / LONG 🟢"
    else:
        sl_struct = max(sw_high15, float(last15["ema50"])) + (0.3 * float(last15["atr"]))
        sl = max(entry + atr * SL_ATR_MULT, sl_struct)
        risk = max(sl - entry, atr * SL_ATR_MULT)
        sl = entry + risk
        tp1, tp2, tp3 = entry - risk * TP_R_MULTS[0], entry - risk * TP_R_MULTS[1], entry - risk * TP_R_MULTS[2]
        side = "SELL / SHORT 🔴"

    # INR P&L calculation (approx, before exchange fees)
    pos_size_inr = CAPITAL_INR * LEVERAGE
    risk_pct = risk / entry
    sl_inr  = round(pos_size_inr * risk_pct)
    tp1_inr = round(sl_inr * TP_R_MULTS[0])
    tp2_inr = round(sl_inr * TP_R_MULTS[1])
    tp3_inr = round(sl_inr * TP_R_MULTS[2])

    return {
        "symbol": sym,
        "side": side,
        "entry": entry,
        "sl": sl, "tp1": tp1, "tp2": tp2, "tp3": tp3,
        "sl_inr": sl_inr, "tp1_inr": tp1_inr, "tp2_inr": tp2_inr, "tp3_inr": tp3_inr,
        "confidence": confidence,
        "patterns": patterns_str,
        "smc": smc_str,
        "chart_pattern": cp_str,
        "buy_pct": buy_pct, "sell_pct": sell_pct,
        "vol_ratio": float(last["vol_ratio"]),
        "adx": float(last["adx"]),
        "sup": float(last["sup20"]), "res": float(last["res20"]),
    }


def fmt(p: float) -> str:
    if p >= 1000: return f"{p:.2f}"
    if p >= 1:    return f"{p:.4f}"
    return f"{p:.6f}"


def main():
    state = load_state()
    today_ist = datetime.now(IST).strftime("%Y-%m-%d")

    if state.get("date") != today_ist:
        state["date"] = today_ist
        state["sent_today"] = 0

    if state["sent_today"] >= MAX_DAILY_SIGNALS:
        logging.info("Daily Sniper limit (%d) reached. Skipping.", MAX_DAILY_SIGNALS)
        return

    ex = init_exchange()
    btc_df = fetch_df(ex, "BTC/USDT", "1h", limit=220)
    btc_trend = get_tf_bias(add_indicators(btc_df)) if btc_df is not None else 0
    btc_lbl = "BULLISH 🟢" if btc_trend == 1 else ("BEARISH 🔴" if btc_trend == -1 else "NEUTRAL ⚪")
    logging.info("BTC 1H: %s | Sent Today: %d/%d", btc_lbl, state["sent_today"], MAX_DAILY_SIGNALS)

    candidates = []
    now_ts = time.time()

    for sym in TOP_COINS:
        if (now_ts - state["cooldowns"].get(sym, 0)) < COOLDOWN_MINUTES * 60:
            continue
        sig = analyze_symbol(ex, sym, btc_trend)
        if sig:
            candidates.append(sig)
        time.sleep(0.2)

    candidates.sort(key=lambda x: x["confidence"], reverse=True)
    for s in candidates:
        if state["sent_today"] >= MAX_DAILY_SIGNALS:
            break

        pair_lbl = "PAXG/USDT (GOLD)" if s["symbol"] == "PAXG/USDT" else s["symbol"]
        msg = (
            f"<b>[BOT 4: MTF MASTER PRO — SNIPER v2]</b>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"<b>Pair:</b> {pair_lbl}\n"
            f"<b>Signal:</b> {s['side']}\n"
            f"<b>Confidence:</b> {s['confidence']}% | MTF: 4/4 (4h/1h/30m/15m)\n"
            f"<b>BTC Filter:</b> {btc_lbl}\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"<b>Entry:</b> <code>{fmt(s['entry'])}</code>\n"
            f"<b>SL (Protected 2.5x ATR / EMA50):</b> <code>{fmt(s['sl'])}</code> (~ -₹{s['sl_inr']})\n"
            f"<b>TP1 (1.5R):</b> <code>{fmt(s['tp1'])}</code> (~ +₹{s['tp1_inr']}) → SL to Entry\n"
            f"<b>TP2 (2.5R):</b> <code>{fmt(s['tp2'])}</code> (~ +₹{s['tp2_inr']})\n"
            f"<b>TP3 (3.5R):</b> <code>{fmt(s['tp3'])}</code> (~ +₹{s['tp3_inr']})\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"<b>Candle Pattern:</b> {s['patterns']}\n"
            f"<b>SMC Setup:</b> {s['smc']}\n"
            f"<b>Chart Pattern / Retest:</b> {s['chart_pattern']}\n"
            f"<b>S/R Zone:</b> Sup <code>{fmt(s['sup'])}</code> | Res <code>{fmt(s['res'])}</code>\n"
            f"<b>Volume:</b> {s['vol_ratio']:.2f}x Avg | ADX: {s['adx']:.1f}\n"
            f"<b>Pressure:</b> Buy {s['buy_pct']}% | Sell {s['sell_pct']}%\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"<i>Sniper #{state['sent_today']+1}/{MAX_DAILY_SIGNALS} • Capital ₹{CAPITAL_INR} @ {LEVERAGE}x Isolated (fees excl.)</i>"
        )
        if send_telegram(msg):
            state["sent_today"] += 1
            state["cooldowns"][s["symbol"]] = now_ts
            logging.info("Sent Sniper signal: %s %s (%d%%)", pair_lbl, s["side"], s["confidence"])

    save_state(state)


if __name__ == "__main__":
    main()
