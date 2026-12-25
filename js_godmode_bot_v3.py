import os
import time
import sqlite3
import logging
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
import ccxt

# ==========================================
# CONFIGURATION & SETTINGS
# ==========================================
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "9129289068:AAGZaRSJkVKZaijXTyOZOok0OCVdZCNjzxk")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "8614440597")

EXCHANGE_ID = "kucoin"
DB_FILE = "js_godmode_v3.db"

# 5-Timeframe + Daily Matrix
TF_DAILY = "1d"
TF_4H = "4h"
TF_1H = "1h"
TF_30M = "30m"
TF_15M = "15m"
TF_5M = "5m"

# Top 50 Liquid Crypto Pairs + Gold (PAXG/USDT = 1:1 Gold Token)
SYMBOLS = [
    "PAXG/USDT",  # GOLD (XAU proxy on KuCoin/CoinDCX)
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT",
    "ADA/USDT", "DOGE/USDT", "AVAX/USDT", "LINK/USDT", "DOT/USDT",
    "TRX/USDT", "LTC/USDT", "BCH/USDT", "UNI/USDT", "ATOM/USDT",
    "NEAR/USDT", "ICP/USDT", "APT/USDT", "OP/USDT", "ARB/USDT",
    "INJ/USDT", "RUNE/USDT", "AAVE/USDT", "FIL/USDT", "STX/USDT",
    "SUI/USDT", "SEI/USDT", "TIA/USDT", "FET/USDT", "RNDR/USDT",
    "GRT/USDT", "IMX/USDT", "ALGO/USDT", "HBAR/USDT", "XLM/USDT",
    "VET/USDT", "SAND/USDT", "MANA/USDT", "AXS/USDT", "EGLD/USDT",
    "THETA/USDT", "FLOW/USDT", "NEO/USDT", "KAVA/USDT", "CRV/USDT",
    "COMP/USDT", "SNX/USDT", "ZEC/USDT", "ENJ/USDT", "CHZ/USDT"
]

MIN_SCORE = 85           # Ultra-strict filter (only top setups)
LEVERAGE = "2x - 3x Isolated"
COOLDOWN_MINUTES = 180   # 3 hours cooldown per coin/direction
ATR_SL_BUFFER = 0.25     # Anti-hunt SL buffer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


# ==========================================
# DATABASE (ANTI-DUPLICATE COOLDOWN)
# ==========================================
def init_db():
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT,
            direction TEXT,
            entry REAL,
            sl REAL,
            tp1 REAL,
            tp2 REAL,
            score INTEGER,
            reasons TEXT,
            created_at INTEGER
        )
    """)
    conn.commit()
    conn.close()


def is_on_cooldown(symbol, direction):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "SELECT created_at FROM signals WHERE symbol=? AND direction=? ORDER BY id DESC LIMIT 1",
        (symbol, direction)
    )
    row = cur.fetchone()
    conn.close()
    if not row:
        return False
    return ((time.time() - row[0]) / 60.0) < COOLDOWN_MINUTES


def save_signal(symbol, direction, entry, sl, tp1, tp2, score, reasons):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO signals (symbol, direction, entry, sl, tp1, tp2, score, reasons, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (symbol, direction, entry, sl, tp1, tp2, score, ", ".join(reasons), int(time.time()))
    )
    conn.commit()
    conn.close()


# ==========================================
# TELEGRAM SENDER
# ==========================================
def send_telegram(message: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logging.warning("Telegram secrets missing! Console alert:\n" + message)
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}
    try:
        r = requests.post(url, json=payload, timeout=15)
        if r.status_code != 200:
            logging.error(f"Telegram API error: {r.text}")
    except Exception as e:
        logging.error(f"Telegram send error: {e}")


# ==========================================
# MARKET DATA & INDICATORS
# ==========================================
def fetch_ohlcv(exchange, symbol, timeframe, limit=120):
    raw = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["dt"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift(1)).abs()
    lc = (df["low"] - df["close"].shift(1)).abs()
    df["atr"] = pd.concat([hl, hc, lc], axis=1).max(axis=1).rolling(14).mean()

    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()

    # RSI (14)
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df["rsi"] = 100 - (100 / (1 + rs))

    # VWAP (Rolling 48 bars)
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    df["vwap"] = (tp * df["volume"]).rolling(48).sum() / (df["volume"].rolling(48).sum() + 1e-9)

    # Volume MA (20)
    df["vol_ma20"] = df["volume"].rolling(20).mean()

    # Candle Anatomy
    df["body"] = (df["close"] - df["open"]).abs()
    df["range"] = (df["high"] - df["low"]).replace(0, 1e-9)
    df["upper_wick"] = df["high"] - df[["open", "close"]].max(axis=1)
    df["lower_wick"] = df[["open", "close"]].min(axis=1) - df["low"]
    return df


def get_btc_1h_bias(exchange):
    """BTC 1H Master Filter for Buy & Sell."""
    try:
        df = add_indicators(fetch_ohlcv(exchange, "BTC/USDT", TF_1H, limit=80))
        last = df.iloc[-2]
        if last["close"] > last["ema20"] > last["ema50"] and last["close"] > last["vwap"]:
            return "BULLISH"
        elif last["close"] < last["ema20"] < last["ema50"] and last["close"] < last["vwap"]:
            return "BEARISH"
        return "NEUTRAL"
    except Exception as e:
        logging.error(f"BTC filter error: {e}")
        return "NEUTRAL"


def find_swings(df: pd.DataFrame, window=3):
    highs, lows = df["high"].values, df["low"].values
    sh, sl = [], []
    for i in range(window, len(df) - window):
        if highs[i] == max(highs[i - window : i + window + 1]):
            sh.append((i, float(highs[i])))
        if lows[i] == min(lows[i - window : i + window + 1]):
            sl.append((i, float(lows[i])))
    return sh, sl


# ==========================================
# CANDLESTICK PATTERN LIBRARY + TRAP FILTER
# ==========================================
def detect_candlesticks(df: pd.DataFrame):
    c = df.iloc[-2]   # Last closed candle
    p = df.iloc[-3]   # Previous candle
    p2 = df.iloc[-4]  # 2 candles ago

    bull_patterns = []
    bear_patterns = []

    # Trap Filters (Screenshot: Long Upper Wick = No Entry)
    long_upper_wick_trap = c["upper_wick"] > c["body"] * 2.2 and c["close"] < c["high"] - 0.55 * c["range"]
    long_lower_wick_trap = c["lower_wick"] > c["body"] * 2.2 and c["close"] > c["low"] + 0.55 * c["range"]

    # Bullish Patterns
    if p["close"] < p["open"] and c["close"] > c["open"] and c["close"] > p["open"] and c["open"] < p["close"]:
        bull_patterns.append("Bullish Engulfing")
    if p["close"] < p["open"] and c["close"] > c["open"] and c["open"] >= p["close"] and c["close"] <= p["open"]:
        bull_patterns.append("Bullish Harami")
    if c["lower_wick"] > c["body"] * 2.0 and c["upper_wick"] < c["body"] * 0.6 and c["close"] > c["open"]:
        bull_patterns.append("Hammer / Pin Bar")
    if (p2["close"] < p2["open"] and p["body"] < p2["body"] * 0.4 and
            c["close"] > c["open"] and c["close"] > (p2["open"] + p2["close"]) / 2):
        bull_patterns.append("Morning Star")
    if p["close"] < p["open"] and c["close"] > c["open"] and c["open"] < p["low"] and c["close"] > (p["open"] + p["close"]) / 2:
        bull_patterns.append("Piercing Line")

    # Bearish Patterns
    if p["close"] > p["open"] and c["close"] < c["open"] and c["close"] < p["open"] and c["open"] > p["close"]:
        bear_patterns.append("Bearish Engulfing")
    if p["close"] > p["open"] and c["close"] < c["open"] and c["open"] <= p["close"] and c["close"] >= p["open"]:
        bear_patterns.append("Bearish Harami")
    if c["upper_wick"] > c["body"] * 2.0 and c["lower_wick"] < c["body"] * 0.6 and c["close"] < c["open"]:
        bear_patterns.append("Shooting Star")
    if (p2["close"] > p2["open"] and p["body"] < p2["body"] * 0.4 and
            c["close"] < c["open"] and c["close"] < (p2["open"] + p2["close"]) / 2):
        bear_patterns.append("Evening Star")
    if p["close"] > p["open"] and c["close"] < c["open"] and c["open"] > p["high"] and c["close"] < (p["open"] + p["close"]) / 2:
        bear_patterns.append("Dark Cloud Cover")

    return bull_patterns, bear_patterns, long_upper_wick_trap, long_lower_wick_trap


# ==========================================
# SMC + FVG + ORDER BLOCK + S/R ZONES + PATTERNS
# ==========================================
def detect_smc_zones_and_patterns(df: pd.DataFrame):
    sh, sl = find_swings(df, window=3)
    if len(sh) < 3 or len(sl) < 3:
        return None

    last = df.iloc[-2]
    prev = df.iloc[-3]
    entry = float(last["close"])

    sh1, sh2 = sh[-1][1], sh[-2][1]
    sl1, sl2 = sl[-1][1], sl[-2][1]
    fib_50 = (max(sh1, sh2) + min(sl1, sl2)) / 2.0

    # Liquidity Sweep
    recent = df.iloc[-8:-2]
    bull_sweep = (recent["low"].min() < sl2) and (entry > sl2)
    bear_sweep = (recent["high"].max() > sh2) and (entry < sh2)

    # BOS / CHoCH
    bull_bos = (entry > sh1) and (prev["close"] <= sh1)
    bear_bos = (entry < sl1) and (prev["close"] >= sl1)

    # FVG
    bull_fvg, bear_fvg = None, None
    for i in range(len(df) - 3, max(len(df) - 18, 2), -1):
        c1, c3 = df.iloc[i - 2], df.iloc[i]
        if bull_fvg is None and c3["low"] > c1["high"]:
            bull_fvg = (float(c1["high"]), float(c3["low"]))
        if bear_fvg is None and c3["high"] < c1["low"]:
            bear_fvg = (float(c3["high"]), float(c1["low"]))

    # Order Block
    bull_ob, bear_ob = None, None
    for i in range(len(df) - 3, max(len(df) - 25, 2), -1):
        row = df.iloc[i]
        if bull_ob is None and row["close"] < row["open"]:
            bull_ob = (float(row["low"]), float(row["high"]))
        if bear_ob is None and row["close"] > row["open"]:
            bear_ob = (float(row["low"]), float(row["high"]))

    in_bull_ob = bull_ob is not None and (last["low"] <= bull_ob[1] and last["close"] >= bull_ob[0])
    in_bear_ob = bear_ob is not None and (last["high"] >= bear_ob[0] and last["close"] <= bear_ob[1])
    in_bull_fvg = bull_fvg is not None and (last["low"] <= bull_fvg[1] and last["close"] >= bull_fvg[0])
    in_bear_fvg = bear_fvg is not None and (last["high"] >= bear_fvg[0] and last["close"] <= bear_fvg[1])

    # S/R Zone (2+ touches within 0.6%)
    tol = 0.006
    near_support = any(abs(last["low"] - p) / p <= tol for _, p in sl[-5:])
    near_resist = any(abs(last["high"] - p) / p <= tol for _, p in sh[-5:])

    # Chart Patterns
    chart_bull, chart_bear = [], []
    if abs(sl[-2][1] - sl[-1][1]) / ((sl[-2][1] + sl[-1][1]) / 2) <= 0.008:
        chart_bull.append("Double Bottom (W)")
    if abs(sh[-2][1] - sh[-1][1]) / ((sh[-2][1] + sh[-1][1]) / 2) <= 0.008:
        chart_bear.append("Double Top (M)")
    if len(sl) >= 3:
        ls, hd, rs = sl[-3][1], sl[-2][1], sl[-1][1]
        if hd < ls * 0.995 and hd < rs * 0.995 and abs(ls - rs) / ((ls + rs) / 2) <= 0.015:
            chart_bull.append("Inverse Head & Shoulders")
    if len(sh) >= 3:
        ls, hd, rs = sh[-3][1], sh[-2][1], sh[-1][1]
        if hd > ls * 1.005 and hd > rs * 1.005 and abs(ls - rs) / ((ls + rs) / 2) <= 0.015:
            chart_bear.append("Head & Shoulders")

    return {
        "sh1": sh1, "sl1": sl1, "fib_50": fib_50,
        "bull_sweep": bull_sweep, "bear_sweep": bear_sweep,
        "bull_bos": bull_bos, "bear_bos": bear_bos,
        "bull_ob": bull_ob, "bear_ob": bear_ob,
        "in_bull_ob": in_bull_ob, "in_bear_ob": in_bear_ob,
        "in_bull_fvg": in_bull_fvg, "in_bear_fvg": in_bear_fvg,
        "near_support": near_support, "near_resist": near_resist,
        "chart_bull": chart_bull, "chart_bear": chart_bear,
    }


# ==========================================
# MAIN MULTI-TIMEFRAME CONFLUENCE ENGINE
# ==========================================
def analyze_symbol(exchange, symbol, btc_bias):
    # Fetch all 6 timeframes (1d, 4h, 1h, 30m, 15m, 5m)
    df_1d = fetch_ohlcv(exchange, symbol, TF_DAILY, limit=10)
    df_4h = add_indicators(fetch_ohlcv(exchange, symbol, TF_4H, limit=80))
    df_1h = add_indicators(fetch_ohlcv(exchange, symbol, TF_1H, limit=80))
    df_30m = add_indicators(fetch_ohlcv(exchange, symbol, TF_30M, limit=80))
    df_15m = add_indicators(fetch_ohlcv(exchange, symbol, TF_15M, limit=120))
    df_5m = add_indicators(fetch_ohlcv(exchange, symbol, TF_5M, limit=120))

    last_15 = df_15m.iloc[-2]
    last_5 = df_5m.iloc[-2]
    entry = float(last_15["close"])
    atr = float(last_15["atr"])

    # 1D PDH/PDL Sweep
    pdh = float(df_1d["high"].iloc[-2])
    pdl = float(df_1d["low"].iloc[-2])
    bull_1d_sweep = float(df_1d["low"].iloc[-1]) < pdl and entry > pdl
    bear_1d_sweep = float(df_1d["high"].iloc[-1]) > pdh and entry < pdh

    # 4H & 1H & 30M Trend Alignment
    tf_4h_bull = df_4h.iloc[-2]["ema20"] > df_4h.iloc[-2]["ema50"]
    tf_1h_bull = df_1h.iloc[-2]["ema20"] > df_1h.iloc[-2]["ema50"]
    tf_30m_bull = df_30m.iloc[-2]["ema20"] > df_30m.iloc[-2]["ema50"]

    tf_4h_bear = df_4h.iloc[-2]["ema20"] < df_4h.iloc[-2]["ema50"]
    tf_1h_bear = df_1h.iloc[-2]["ema20"] < df_1h.iloc[-2]["ema50"]
    tf_30m_bear = df_30m.iloc[-2]["ema20"] < df_30m.iloc[-2]["ema50"]

    # 1H 3-Candle Top-Down Range Rejection
    h1_prev, h1_curr = df_1h.iloc[-3], df_1h.iloc[-2]
    h1_range_high, h1_range_low = float(h1_prev["high"]), float(h1_prev["low"])
    h1_bull_rej = h1_curr["low"] < h1_range_low and h1_curr["close"] > h1_range_low
    h1_bear_rej = h1_curr["high"] > h1_range_high and h1_curr["close"] < h1_range_high

    # Volume Surge
    vol_surge = last_15["volume"] > (last_15["vol_ma20"] * 1.3)

    # SMC + Zones + Patterns (15m primary + 5m confirmation)
    smc_15 = detect_smc_zones_and_patterns(df_15m)
    if not smc_15:
        return None
    bull_cdl, bear_cdl, trap_upper, trap_lower = detect_candlesticks(df_15m)
    bull_cdl_5m, bear_cdl_5m, _, _ = detect_candlesticks(df_5m)

    is_gold = (symbol == "PAXG/USDT")
    allow_long = is_gold or (btc_bias != "BEARISH")
    allow_short = is_gold or (btc_bias != "BULLISH")

    # ---------- BULLISH SCORE ----------
    b_score, b_reasons = 0, []
    if allow_long and not trap_upper:
        if bull_1d_sweep:
            b_score += 20; b_reasons.append("1D PDL Liquidity Sweep")
        if h1_bull_rej:
            b_score += 15; b_reasons.append("1H Range Low Rejection")
        if tf_4h_bull and tf_1h_bull and tf_30m_bull:
            b_score += 20; b_reasons.append("MTF Align (4H+1H+30m Bull)")
        elif tf_1h_bull and tf_30m_bull:
            b_score += 10; b_reasons.append("MTF Align (1H+30m Bull)")
        if smc_15["in_bull_ob"] and smc_15["in_bull_fvg"]:
            b_score += 20; b_reasons.append("OB + FVG Overlap Pullback")
        elif smc_15["in_bull_ob"] or smc_15["in_bull_fvg"]:
            b_score += 12; b_reasons.append("OB/FVG Zone Pullback")
        if smc_15["bull_bos"] or smc_15["bull_sweep"]:
            b_score += 12; b_reasons.append("BOS / LTF Sweep")
        if smc_15["near_support"]:
            b_score += 8; b_reasons.append("Support Zone (2+ Touch)")
        if entry >= last_15["vwap"]:
            b_score += 8; b_reasons.append("Above VWAP")
        if vol_surge:
            b_score += 8; b_reasons.append("Volume Surge")
        if bull_cdl or bull_cdl_5m:
            names = list(set(bull_cdl + bull_cdl_5m))
            b_score += 12; b_reasons.append(f"Candles: {', '.join(names)}")
        if smc_15["chart_bull"]:
            b_score += 10; b_reasons.append(f"Pattern: {', '.join(smc_15['chart_bull'])}")
        if not is_gold and btc_bias == "BULLISH":
            b_score += 8; b_reasons.append("BTC 1H Filter: BULLISH")

    # ---------- BEARISH SCORE ----------
    s_score, s_reasons = 0, []
    if allow_short and not trap_lower:
        if bear_1d_sweep:
            s_score += 20; s_reasons.append("1D PDH Liquidity Sweep")
        if h1_bear_rej:
            s_score += 15; s_reasons.append("1H Range High Rejection")
        if tf_4h_bear and tf_1h_bear and tf_30m_bear:
            s_score += 20; s_reasons.append("MTF Align (4H+1H+30m Bear)")
        elif tf_1h_bear and tf_30m_bear:
            s_score += 10; s_reasons.append("MTF Align (1H+30m Bear)")
        if smc_15["in_bear_ob"] and smc_15["in_bear_fvg"]:
            s_score += 20; s_reasons.append("OB + FVG Overlap Pullback")
        elif smc_15["in_bear_ob"] or smc_15["in_bear_fvg"]:
            s_score += 12; s_reasons.append("OB/FVG Zone Pullback")
        if smc_15["bear_bos"] or smc_15["bear_sweep"]:
            s_score += 12; s_reasons.append("BOS / LTF Sweep")
        if smc_15["near_resist"]:
            s_score += 8; s_reasons.append("Resistance Zone (2+ Touch)")
        if entry <= last_15["vwap"]:
            s_score += 8; s_reasons.append("Below VWAP")
        if vol_surge:
            s_score += 8; s_reasons.append("Volume Surge")
        if bear_cdl or bear_cdl_5m:
            names = list(set(bear_cdl + bear_cdl_5m))
            s_score += 12; s_reasons.append(f"Candles: {', '.join(names)}")
        if smc_15["chart_bear"]:
            s_score += 10; s_reasons.append(f"Pattern: {', '.join(smc_15['chart_bear'])}")
        if not is_gold and btc_bias == "BEARISH":
            s_score += 8; s_reasons.append("BTC 1H Filter: BEARISH")

    # Select Final Signal
    if b_score >= MIN_SCORE and b_score > s_score:
        direction = "LONG"
        score = min(b_score, 100)
        reasons = b_reasons
        ob_low = smc_15["bull_ob"][0] if smc_15["bull_ob"] else smc_15["sl1"]
        sl_price = min(ob_low, entry - atr * 1.2) - (atr * ATR_SL_BUFFER)
        tp1 = max(smc_15["sh1"], entry + (entry - sl_price) * 1.5)
        tp2 = max(h1_range_high, pdh if pdh > entry else tp1 * 1.02)
    elif s_score >= MIN_SCORE and s_score > b_score:
        direction = "SHORT"
        score = min(s_score, 100)
        reasons = s_reasons
        ob_high = smc_15["bear_ob"][1] if smc_15["bear_ob"] else smc_15["sh1"]
        sl_price = max(ob_high, entry + atr * 1.2) + (atr * ATR_SL_BUFFER)
        tp1 = min(smc_15["sl1"], entry - (sl_price - entry) * 1.5)
        tp2 = min(h1_range_low, pdl if pdl < entry else tp1 * 0.98)
    else:
        return None

    return {
        "symbol": "GOLD (PAXG/USDT)" if is_gold else symbol,
        "raw_symbol": symbol,
        "direction": direction,
        "entry": round(entry, 6),
        "sl": round(sl_price, 6),
        "tp1": round(tp1, 6),
        "tp2": round(tp2, 6),
        "score": score,
        "reasons": reasons,
        "btc_bias": btc_bias,
    }


def format_alert(sig):
    emoji = "🟢" if sig["direction"] == "LONG" else "🔴"
    reasons_text = "\n".join([f"  • {r}" for r in sig["reasons"]])
    return (
        f"{emoji} <b>JS GOD-MODE SMC + PA v3.0</b>\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"🪙 <b>Asset:</b> {sig['symbol']} | <b>{sig['direction']}</b>\n"
        f"⚡ <b>Confluence Score:</b> {sig['score']}/100\n"
        f"🧭 <b>BTC 1H Filter:</b> {sig['btc_bias']}\n"
        f"⏱ <b>MTF:</b> 1D → 4H → 1H → 30m → 15m → 5m\n"
        f"🛡 <b>Leverage:</b> {LEVERAGE}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📍 <b>Entry:</b> <code>{sig['entry']}</code>\n"
        f"🛑 <b>SL (OB Protected):</b> <code>{sig['sl']}</code>\n"
        f"🎯 <b>T1 (Book 50% + SL→BE):</b> <code>{sig['tp1']}</code>\n"
        f"🚀 <b>T2 (1H/PDH-PDL Target):</b> <code>{sig['tp2']}</code>\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"🧠 <b>Confirmed Rules:</b>\n{reasons_text}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"🕒 {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )


def main():
    init_db()
    exchange = getattr(ccxt, EXCHANGE_ID)({"enableRateLimit": True})
    btc_bias = get_btc_1h_bias(exchange)
    logging.info(f"BTC 1H Master Filter: {btc_bias} | Scanning {len(SYMBOLS)} assets...")

    for sym in SYMBOLS:
        try:
            sig = analyze_symbol(exchange, sym, btc_bias)
            if sig and not is_on_cooldown(sym, sig["direction"]):
                save_signal(
                    sym, sig["direction"], sig["entry"],
                    sig["sl"], sig["tp1"], sig["tp2"], sig["score"], sig["reasons"]
                )
                send_telegram(format_alert(sig))
                logging.info(f"SIGNAL SENT: {sym} {sig['direction']} (Score: {sig['score']})")
            time.sleep(0.35)
        except Exception as e:
            logging.error(f"Error scanning {sym}: {e}")


if __name__ == "__main__":
    main()
