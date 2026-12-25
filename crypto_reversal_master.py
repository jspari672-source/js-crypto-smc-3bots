import os
import json
import time
import logging
from datetime import datetime, timezone, timedelta
import ccxt
import numpy as np
import pandas as pd
import requests

# ============================================================
# [BOT 5: PURE SMC + ICT + VOLUME PROFILE POC + S/R SNIPER]
# ZERO Lagging Indicators (Different from Bots 1, 2, 3, 4)
# Top 30 Coins | 4/4 MTF Structure (4h/1h/30m/15m) | BTC 1H
# 95%+ Strict Confirmation | SL 2.0x ATR | T1 1.5R | T2 2.5R | T3 3.5R
# ============================================================

TELEGRAM_BOT_TOKEN = (os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN") or "9129289068:AAGZaRSJkVKZaijXTyOZOok0OCVdZCNjzxk").strip()
TELEGRAM_CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "8614440597").strip()

STATE_FILE = "crypto_reversal_state.json"
IST = timezone(timedelta(hours=5, minutes=30))

TIMEFRAME = "15m"
MTF_TIMEFRAMES = ["4h", "1h", "30m", "15m"]
HTF_TIMEFRAME = "1h"

MAX_DAILY_SIGNALS = 6        # Din mein max 6 confirm trades
COOLDOWN_MINUTES = 240       # Same coin 4 ghante block
SL_ATR_MULT = 2.0            # Safe SL (2.0x ATR)
RR_TARGETS = (1.5, 2.5, 3.5) # T1 (Move SL to BE), T2, T3
MIN_CONFLUENCE_PCT = 95.0    # 95%+ strict filter
SR_LOOKBACK = 40             # Support/Resistance lookback candles
SR_TOLERANCE_PCT = 0.005     # 0.5% S/R zone range

TOP_COINS = [
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT",
    "OP/USDT", "AVAX/USDT", "LINK/USDT", "SUI/USDT", "ARB/USDT",
    "NEAR/USDT", "DOGE/USDT", "ADA/USDT", "APT/USDT", "INJ/USDT",
    "DOT/USDT", "LTC/USDT", "BCH/USDT", "UNI/USDT", "ATOM/USDT",
    "ETC/USDT", "XLM/USDT", "FIL/USDT", "TIA/USDT", "SEI/USDT",
    "RUNE/USDT", "AAVE/USDT", "LDO/USDT", "PAXG/USDT", "XAUT/USDT"
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
exchange = ccxt.kucoin({"enableRateLimit": True})


def now_ist():
    return datetime.now(IST)


def load_state():
    today = now_ist().strftime("%Y-%m-%d")
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
                data.setdefault("cooldowns", {})
                data.setdefault("daily_date", today)
                data.setdefault("daily_count", 0)
                if data["daily_date"] != today:
                    data["daily_date"] = today
                    data["daily_count"] = 0
                return data
        except Exception:
            pass
    return {"cooldowns": {}, "daily_date": today, "daily_count": 0}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def send_telegram(msg):
    print(msg)
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "HTML"},
            timeout=15
        )
        logging.info("Telegram status: %s", r.status_code)
    except Exception as e:
        logging.error("Telegram error: %s", e)


def fetch_ohlcv(symbol, tf=TIMEFRAME, limit=220):
    bars = exchange.fetch_ohlcv(symbol, timeframe=tf, limit=limit)
    df = pd.DataFrame(bars, columns=["t", "open", "high", "low", "close", "volume"])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna().reset_index(drop=True)
    # Sirf ATR (SL/TP sizing ke liye) + Volume Average
    prev_c = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_c).abs(),
        (df["low"] - prev_c).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    df["vol_ma20"] = df["volume"].rolling(20).mean()
    return df


# ================= PURE MARKET STRUCTURE (ZERO INDICATORS) =================
def get_structure_bias(df, lookback=24):
    """Swing High/Low + Equilibrium (50% Premium/Discount) se pure trend bias."""
    if len(df) < lookback + 5:
        return 0
    recent = df.iloc[-(lookback + 2):-2]
    first_half = recent.iloc[:lookback // 2]
    second_half = recent.iloc[lookback // 2:]

    hh = second_half["high"].max() > first_half["high"].max()
    hl = second_half["low"].min() > first_half["low"].min()
    lh = second_half["high"].max() < first_half["high"].max()
    ll = second_half["low"].min() < first_half["low"].min()

    price = float(df["close"].iloc[-2])
    eq = (float(recent["high"].max()) + float(recent["low"].min())) / 2.0

    if (hh and hl) or (price > eq and (hh or hl)):
        return 1   # BULLISH STRUCTURE
    if (lh and ll) or (price < eq and (lh or ll)):
        return -1  # BEARISH STRUCTURE
    return 0


def get_btc_1h_structure():
    try:
        df = fetch_ohlcv("BTC/USDT", HTF_TIMEFRAME, limit=100)
        b = get_structure_bias(df, lookback=24)
        return "BULLISH" if b == 1 else ("BEARISH" if b == -1 else "NEUTRAL")
    except Exception as e:
        logging.warning("BTC 1H structure error: %s", e)
        return "NEUTRAL"


# ================= VOLUME PROFILE POC & S/R =================
def get_poc_level(df, lookback=60, bins=20):
    recent = df.iloc[-(lookback + 2):-2]
    hist, bin_edges = np.histogram(recent["close"], bins=bins, weights=recent["volume"])
    max_idx = np.argmax(hist)
    return float((bin_edges[max_idx] + bin_edges[max_idx + 1]) / 2.0)


def get_support_resistance(df, lookback=SR_LOOKBACK):
    recent = df.iloc[-(lookback + 2):-2]
    return float(recent["low"].min()), float(recent["high"].max())


# ================= SMC / ICT / CANDLE ENGINE =================
def detect_smc_setups(df, side):
    c = df.iloc[-2]
    p1 = df.iloc[-3]
    p2 = df.iloc[-4]
    recent = df.iloc[-26:-2]

    body = abs(c["close"] - c["open"])
    rng = max(c["high"] - c["low"], 1e-9)
    lower_wick = min(c["open"], c["close"]) - c["low"]
    upper_wick = c["high"] - max(c["open"], c["close"])

    support, resistance = get_support_resistance(df, SR_LOOKBACK)
    poc = get_poc_level(df)
    price = float(c["close"])
    eq_level = (support + resistance) / 2.0

    # 1. Liquidity Sweep (SSL / BSL)
    swing_low = float(recent["low"].iloc[:-3].min())
    swing_high = float(recent["high"].iloc[:-3].max())
    ssl_sweep = (df["low"].iloc[-5:-1].min() < swing_low) and (price > swing_low)
    bsl_sweep = (df["high"].iloc[-5:-1].max() > swing_high) and (price < swing_high)

    # 2. Fair Value Gap (FVG)
    bull_fvg = any(df["low"].iloc[i] > df["high"].iloc[i - 2] for i in range(-8, -1))
    bear_fvg = any(df["high"].iloc[i] < df["low"].iloc[i - 2] for i in range(-8, -1))

    # 3. Order Block (OB) Presence + Mitigation
    ob_bull = False
    ob_bear = False
    ob_zone = "N/A"
    for i in range(-25, -3):
        ci, ni = df.iloc[i], df.iloc[i + 1]
        atr_i = max(float(df["atr"].iloc[i]), 1e-9)
        if ci["close"] < ci["open"] and (ni["close"] - ni["open"]) > 1.2 * atr_i:
            if c["low"] <= ci["high"] * 1.006 and price >= ci["low"]:
                ob_bull = True
                ob_zone = f"{ci['low']:.6g}-{ci['high']:.6g}"
        if ci["close"] > ci["open"] and (ni["open"] - ni["close"]) > 1.2 * atr_i:
            if c["high"] >= ci["low"] * 0.994 and price <= ci["high"]:
                ob_bear = True
                ob_zone = f"{ci['low']:.6g}-{ci['high']:.6g}"

    # 4. Break of Structure (BOS / CHoCH)
    bull_bos = price > float(recent["high"].iloc[:-4].max())
    bear_bos = price < float(recent["low"].iloc[:-4].min())

    # 5. S/R Zone Touch + Candlestick Pattern
    candle_names = []
    if side == "BUY":
        at_sr = (abs(c["low"] - support) / max(support, 1e-9) <= SR_TOLERANCE_PCT) or (c["low"] <= support and price > support)
        if lower_wick >= 2.0 * max(body, 1e-9) and upper_wick <= rng * 0.30 and c["close"] >= c["open"]:
            candle_names.append("Hammer/PinBar")
        if p1["close"] < p1["open"] and c["close"] > c["open"] and c["close"] >= p1["open"] and c["open"] <= p1["close"]:
            candle_names.append("Bullish Engulfing")
        if p2["close"] < p2["open"] and abs(p1["close"] - p1["open"]) < abs(p2["close"] - p2["open"]) * 0.5 and c["close"] > c["open"]:
            candle_names.append("Morning Star")
        if body / rng <= 0.18 and lower_wick >= rng * 0.55:
            candle_names.append("Dragonfly Doji")

        checks = [
            ssl_sweep or ob_bull,                # Liquidity Sweep or OB Mitigation
            bull_fvg,                            # Bullish FVG Present
            bull_bos or (price > p1["high"]),    # BOS / Micro-CHoCH
            at_sr or (price <= eq_level * 1.005),# Support or Discount Zone
            price >= poc * 0.995,                # Holding above/near Volume POC
            len(candle_names) > 0,               # Confirmed Bullish Reversal Candle
            c["volume"] > c["vol_ma20"] * 1.1,   # Institutional Volume Displacement
            c["close"] > c["open"],              # Bullish Body Close
        ]
        triggers = [t for ok, t in [
            (ssl_sweep, "SSL Sweep"), (ob_bull, "OrderBlock"), (bull_fvg, "Bull FVG"),
            (bull_bos, "BOS/CHoCH"), (at_sr, "Support Zone"), (price >= poc * 0.995, "POC Hold")
        ] if ok]
    else:
        at_sr = (abs(c["high"] - resistance) / max(resistance, 1e-9) <= SR_TOLERANCE_PCT) or (c["high"] >= resistance and price < resistance)
        if upper_wick >= 2.0 * max(body, 1e-9) and lower_wick <= rng * 0.30 and c["close"] <= c["open"]:
            candle_names.append("Shooting Star/PinBar")
        if p1["close"] > p1["open"] and c["close"] < c["open"] and c["close"] <= p1["open"] and c["open"] >= p1["close"]:
            candle_names.append("Bearish Engulfing")
        if p2["close"] > p2["open"] and abs(p1["close"] - p1["open"]) < abs(p2["close"] - p2["open"]) * 0.5 and c["close"] < c["open"]:
            candle_names.append("Evening Star")
        if body / rng <= 0.18 and upper_wick >= rng * 0.55:
            candle_names.append("Gravestone Doji")

        checks = [
            bsl_sweep or ob_bear,                # Liquidity Sweep or OB Mitigation
            bear_fvg,                            # Bearish FVG Present
            bear_bos or (price < p1["low"]),     # BOS / Micro-CHoCH
            at_sr or (price >= eq_level * 0.995),# Resistance or Premium Zone
            price <= poc * 1.005,                # Holding below/near Volume POC
            len(candle_names) > 0,               # Confirmed Bearish Reversal Candle
            c["volume"] > c["vol_ma20"] * 1.1,   # Institutional Volume Displacement
            c["close"] < c["open"],              # Bearish Body Close
        ]
        triggers = [t for ok, t in [
            (bsl_sweep, "BSL Sweep"), (ob_bear, "OrderBlock"), (bear_fvg, "Bear FVG"),
            (bear_bos, "BOS/CHoCH"), (at_sr, "Resistance Zone"), (price <= poc * 1.005, "POC Reject")
        ] if ok]

    pct = (sum(checks) / len(checks)) * 100
    return pct, triggers, candle_names, ob_zone, poc, support, resistance


# ================= MAIN SCANNER =================
def check_confirmed_signal(sym, dfs, btc_trend, state):
    if state["daily_count"] >= MAX_DAILY_SIGNALS:
        return
    if (time.time() - state["cooldowns"].get(sym, 0)) < COOLDOWN_MINUTES * 60:
        return

    # 4/4 MTF Market Structure Alignment (4h, 1h, 30m, 15m)
    biases = [get_structure_bias(dfs[tf]) for tf in MTF_TIMEFRAMES]
    if all(b == 1 for b in biases):
        side, emoji = "BUY", "🟢"
    elif all(b == -1 for b in biases):
        side, emoji = "SELL", "🔴"
    else:
        return

    # HARD BTC 1H STRUCTURE FILTER (BULLISH -> BUY only, BEARISH -> SELL only; skip for BTC & Gold)
    if sym not in ("BTC/USDT", "PAXG/USDT", "XAUT/USDT"):
        if side == "BUY" and btc_trend != "BULLISH":
            return
        if side == "SELL" and btc_trend != "BEARISH":
            return

    df = dfs[TIMEFRAME]
    c = df.iloc[-2]
    price = float(c["close"])
    atr = float(c["atr"])
    if np.isnan(atr) or atr <= 0:
        return

    pct, triggers, candles, ob_zone, poc, support, resistance = detect_smc_setups(df, side)
    if pct < MIN_CONFLUENCE_PCT:
        return

    risk = atr * SL_ATR_MULT
    if side == "BUY":
        sl = price - risk
        t1, t2, t3 = price + risk * RR_TARGETS[0], price + risk * RR_TARGETS[1], price + risk * RR_TARGETS[2]
        sr_label = f"Support {support:.6g}"
    else:
        sl = price + risk
        t1, t2, t3 = price - risk * RR_TARGETS[0], price - risk * RR_TARGETS[1], price - risk * RR_TARGETS[2]
        sr_label = f"Resistance {resistance:.6g}"

    pair_lbl = f"{sym} (GOLD)" if sym in ("PAXG/USDT", "XAUT/USDT") else sym
    msg = (
        f"{emoji} <b>[BOT 5: PURE SMC + ICT + POC SNIPER] ({state['daily_count']+1}/{MAX_DAILY_SIGNALS})</b>\n"
        f"<b>Pair:</b> {pair_lbl} | <b>Signal:</b> {side}\n"
        f"<b>Confluence:</b> {pct:.0f}% | <b>MTF Structure:</b> 4/4 (4h/1h/30m/15m)\n"
        f"<b>BTC 1H Structure:</b> {btc_trend}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📍 <b>Entry:</b> {price:.6g}\n"
        f"🛑 <b>Stop Loss (2.0x ATR):</b> {sl:.6g}\n"
        f"🎯 <b>T1 (1.5R - Move SL to BE):</b> {t1:.6g}\n"
        f"🎯 <b>T2 (2.5R):</b> {t2:.6g}\n"
        f"🎯 <b>T3 (3.5R):</b> {t3:.6g}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📊 <b>Zone:</b> {sr_label} | <b>POC:</b> {poc:.6g} | <b>OB:</b> {ob_zone}\n"
        f"🕯️ <b>Candle:</b> {', '.join(candles)}\n"
        f"🧠 <b>SMC ({len(triggers)}):</b> {', '.join(triggers)}\n"
        f"⏰ {now_ist().strftime('%d-%b %I:%M %p IST')}"
    )
    send_telegram(msg)
    state["daily_count"] += 1
    state["cooldowns"][sym] = time.time()


def main():
    state = load_state()
    btc_trend = get_btc_1h_structure()
    logging.info("BTC 1H Structure: %s | Sent Today: %d/%d | Scanning Top %d Coins", btc_trend, state["daily_count"], MAX_DAILY_SIGNALS, len(TOP_COINS))

    for sym in TOP_COINS:
        if state["daily_count"] >= MAX_DAILY_SIGNALS:
            break
        try:
            dfs = {tf: fetch_ohlcv(sym, tf, limit=220 if tf == TIMEFRAME else 100) for tf in MTF_TIMEFRAMES}
            check_confirmed_signal(sym, dfs, btc_trend, state)
            time.sleep(0.4)  # KuCoin rate-limit protection
        except Exception as e:
            logging.error("Error on %s: %s", sym, e)

    save_state(state)


if __name__ == "__main__":
    main()
