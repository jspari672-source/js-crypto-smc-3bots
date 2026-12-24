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
# [BOT 5: SMC + ICT + S/R + CANDLE CONFIRMED SNIPER PRO]
# Top 30 Coins | 4/4 MTF (4h/1h/30m/15m) | Hard BTC 1H Filter
# 95%+ Confluence | SL 2.0x ATR | T1 1.5R | T2 2.5R | T3 3.5R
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
MIN_SMC_TRIGGERS = 2         # Kam se kam 2 SMC/Chart triggers zaroori
SR_LOOKBACK = 40             # Support/Resistance lookback candles
SR_TOLERANCE_PCT = 0.004     # 0.4% S/R zone range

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
    return df.dropna().reset_index(drop=True)


def add_indicators(df):
    df = df.copy()
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]

    for p in (9, 15, 50, 200):
        df[f"ema{p}"] = c.ewm(span=p, adjust=False).mean()

    tp = (h + l + c) / 3
    df["vwap"] = (tp * v).rolling(96, min_periods=1).sum() / v.rolling(96, min_periods=1).sum().replace(0, np.nan)

    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    df["macd"] = e12 - e26
    df["macd_sig"] = df["macd"].ewm(span=9, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()

    up = h.diff()
    dn = -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    pdi = 100 * pdm.ewm(alpha=1/14).mean() / df["atr"].replace(0, np.nan)
    mdi = 100 * mdm.ewm(alpha=1/14).mean() / df["atr"].replace(0, np.nan)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=1/14).mean()

    hl2 = (h + l) / 2
    atr10 = tr.rolling(10).mean()
    upper = hl2 + 3.0 * atr10
    lower = hl2 - 3.0 * atr10
    st = [1] * len(df)
    for i in range(1, len(df)):
        if c.iloc[i] > upper.iloc[i - 1]:
            st[i] = 1
        elif c.iloc[i] < lower.iloc[i - 1]:
            st[i] = -1
        else:
            st[i] = st[i - 1]
    df["st"] = st

    df["bb_mid"] = c.rolling(20).mean()
    df["vol_ma20"] = v.rolling(20).mean()
    df["obv"] = (np.sign(c.diff()).fillna(0) * v).cumsum()
    df["obv_ema"] = df["obv"].ewm(span=20, adjust=False).mean()

    return df


def get_tf_bias(df):
    c = df.iloc[-2]
    bull = sum([c["ema9"] > c["ema15"], c["close"] > c["ema50"], c["macd"] > c["macd_sig"]])
    bear = sum([c["ema9"] < c["ema15"], c["close"] < c["ema50"], c["macd"] < c["macd_sig"]])
    if bull >= 2:
        return 1
    if bear >= 2:
        return -1
    return 0


def get_btc_trend():
    df = add_indicators(fetch_ohlcv("BTC/USDT", HTF_TIMEFRAME, limit=120))
    c = df.iloc[-2]
    if c["close"] > c["ema50"] and c["st"] == 1:
        return "BULLISH"
    elif c["close"] < c["ema50"] and c["st"] == -1:
        return "BEARISH"
    return "NEUTRAL"


# ================= SUPPORT / RESISTANCE + CANDLESTICK FILTER =================
def get_support_resistance(df, lookback=SR_LOOKBACK):
    recent = df.iloc[-(lookback + 2):-2]
    support = float(recent["low"].min())
    resistance = float(recent["high"].max())
    return support, resistance


def detect_sr_and_candle(df, side, tolerance_pct=SR_TOLERANCE_PCT):
    support, resistance = get_support_resistance(df, lookback=SR_LOOKBACK)
    c = df.iloc[-2]
    p1 = df.iloc[-3]
    p2 = df.iloc[-4]

    body = abs(c["close"] - c["open"])
    rng = max(c["high"] - c["low"], 1e-9)
    lower_wick = min(c["open"], c["close"]) - c["low"]
    upper_wick = c["high"] - max(c["open"], c["close"])

    patterns = []

    if side == "BUY":
        at_support = (abs(c["low"] - support) / max(support, 1e-9) <= tolerance_pct) or (c["low"] <= support and c["close"] > support)
        if not at_support:
            return False, support, resistance, patterns

        if lower_wick >= 2.0 * max(body, 1e-9) and upper_wick <= rng * 0.25 and c["close"] >= c["open"]:
            patterns.append("Hammer")
        if body / rng <= 0.15 and lower_wick >= rng * 0.60:
            patterns.append("Dragonfly Doji")
        if p1["close"] < p1["open"] and c["close"] > c["open"] and c["close"] >= p1["open"] and c["open"] <= p1["close"]:
            patterns.append("Bullish Engulfing")
        if p1["close"] < p1["open"] and c["close"] > c["open"] and c["high"] < p1["open"] and c["low"] > p1["close"]:
            patterns.append("Bullish Harami")
        if abs(p1["low"] - c["low"]) / max(c["low"], 1e-9) <= 0.0015 and p1["close"] < p1["open"] and c["close"] > c["open"]:
            patterns.append("Tweezer Bottom")
        if p2["close"] < p2["open"] and abs(p1["close"] - p1["open"]) < abs(p2["close"] - p2["open"]) * 0.5 and c["close"] > c["open"] and c["close"] > (p2["open"] + p2["close"]) / 2:
            patterns.append("Morning Star")

        return len(patterns) > 0, support, resistance, patterns

    else:  # SELL
        at_resistance = (abs(c["high"] - resistance) / max(resistance, 1e-9) <= tolerance_pct) or (c["high"] >= resistance and c["close"] < resistance)
        if not at_resistance:
            return False, support, resistance, patterns

        if upper_wick >= 2.0 * max(body, 1e-9) and lower_wick <= rng * 0.25 and c["close"] <= c["open"]:
            patterns.append("Shooting Star")
        if body / rng <= 0.15 and upper_wick >= rng * 0.60:
            patterns.append("Gravestone Doji")
        if p1["close"] > p1["open"] and c["close"] < c["open"] and c["close"] <= p1["open"] and c["open"] >= p1["close"]:
            patterns.append("Bearish Engulfing")
        if p1["close"] > p1["open"] and c["close"] < c["open"] and c["high"] < p1["close"] and c["low"] > p1["open"]:
            patterns.append("Bearish Harami")
        if abs(p1["high"] - c["high"]) / max(c["high"], 1e-9) <= 0.0015 and p1["close"] > p1["open"] and c["close"] < c["open"]:
            patterns.append("Tweezer Top")
        if p2["close"] > p2["open"] and abs(p1["close"] - p1["open"]) < abs(p2["close"] - p2["open"]) * 0.5 and c["close"] < c["open"] and c["close"] < (p2["open"] + p2["close"]) / 2:
            patterns.append("Evening Star")

        return len(patterns) > 0, support, resistance, patterns


# ================= SMC / ICT / PATTERN ENGINE =================
def detect_smc_patterns(df, side):
    triggers = []
    c = df.iloc[-2]
    p1 = df.iloc[-3]
    p2 = df.iloc[-4]
    recent = df.iloc[-22:-2]

    body = abs(c["close"] - c["open"])
    rng = max(c["high"] - c["low"], 1e-9)
    lower_wick = min(c["open"], c["close"]) - c["low"]
    upper_wick = c["high"] - max(c["open"], c["close"])

    if body / rng < 0.25:
        return triggers

    if side == "BUY":
        if p2["high"] < c["low"] or (df.iloc[-5]["high"] < p1["low"]):
            triggers.append("Bullish FVG")

        swing_high = recent["high"].iloc[:-3].max()
        if c["close"] > swing_high:
            triggers.append("Bullish BOS/CHoCH")

        swing_low = recent["low"].iloc[:-2].min()
        if df.iloc[-4:-1]["low"].min() < swing_low and c["close"] > swing_low:
            triggers.append("SSL Liquidity Sweep")

        if c["low"] <= max(c["ema9"], c["ema15"]) * 1.002 and c["close"] > c["ema9"] and c["ema9"] > c["ema15"]:
            triggers.append("9/15 EMA Bounce")

        bull_engulf = (p1["close"] < p1["open"]) and (c["close"] > c["open"]) and (c["close"] >= p1["open"]) and (c["open"] <= p1["close"])
        hammer = (lower_wick >= 2.0 * body) and (upper_wick <= body * 0.6) and (c["close"] > c["open"])
        morning_star = (p2["close"] < p2["open"]) and (abs(p1["close"] - p1["open"]) < abs(p2["close"] - p2["open"]) * 0.5) and (c["close"] > c["open"]) and (c["close"] > (p2["open"] + p2["close"]) / 2)
        if bull_engulf:
            triggers.append("Bullish Engulfing")
        elif hammer:
            triggers.append("Bullish Hammer")
        elif morning_star:
            triggers.append("Morning Star")

        lows = recent["low"].values
        low_near = np.sum(np.abs(lows - lows.min()) / lows.min() < 0.005)
        if low_near >= 2 and c["close"] > c["ema15"]:
            triggers.append("Double/Triple Bottom Zone")

    else:  # SELL
        if p2["low"] > c["high"] or (df.iloc[-5]["low"] > p1["high"]):
            triggers.append("Bearish FVG")

        swing_low = recent["low"].iloc[:-3].min()
        if c["close"] < swing_low:
            triggers.append("Bearish BOS/CHoCH")

        swing_high = recent["high"].iloc[:-2].max()
        if df.iloc[-4:-1]["high"].max() > swing_high and c["close"] < swing_high:
            triggers.append("BSL Liquidity Sweep")

        if c["high"] >= min(c["ema9"], c["ema15"]) * 0.998 and c["close"] < c["ema9"] and c["ema9"] < c["ema15"]:
            triggers.append("9/15 EMA Rejection")

        bear_engulf = (p1["close"] > p1["open"]) and (c["close"] < c["open"]) and (c["close"] <= p1["open"]) and (c["open"] >= p1["close"])
        shooting_star = (upper_wick >= 2.0 * body) and (lower_wick <= body * 0.6) and (c["close"] < c["open"])
        evening_star = (p2["close"] > p2["open"]) and (abs(p1["close"] - p1["open"]) < abs(p2["close"] - p2["open"]) * 0.5) and (c["close"] < c["open"]) and (c["close"] < (p2["open"] + p2["close"]) / 2)
        if bear_engulf:
            triggers.append("Bearish Engulfing")
        elif shooting_star:
            triggers.append("Shooting Star")
        elif evening_star:
            triggers.append("Evening Star")

        highs = recent["high"].values
        high_near = np.sum(np.abs(highs - highs.max()) / highs.max() < 0.005)
        if high_near >= 2 and c["close"] < c["ema15"]:
            triggers.append("Double/Triple Top Zone")

    return triggers


# ================= MAIN CONFIRMED SIGNAL SCANNER =================
def check_confirmed_signal(sym, dfs, btc_trend, state):
    if state["daily_count"] >= MAX_DAILY_SIGNALS:
        return
    if (time.time() - state["cooldowns"].get(sym, 0)) < COOLDOWN_MINUTES * 60:
        return

    # 4/4 MTF Alignment (4h, 1h, 30m, 15m)
    biases = [get_tf_bias(dfs[tf]) for tf in MTF_TIMEFRAMES]
    if all(b == 1 for b in biases):
        mtf_side = "BUY"
    elif all(b == -1 for b in biases):
        mtf_side = "SELL"
    else:
        return

    # HARD BTC 1H FILTER (skip for BTC & Gold)
    if sym not in ("BTC/USDT", "PAXG/USDT", "XAUT/USDT"):
        if mtf_side == "BUY" and btc_trend != "BULLISH":
            return
        if mtf_side == "SELL" and btc_trend != "BEARISH":
            return

    df = dfs[TIMEFRAME]
    htf = dfs[HTF_TIMEFRAME]
    c = df.iloc[-2]
    h = htf.iloc[-2]
    price = float(c["close"])
    atr = float(c["atr"])
    if np.isnan(atr) or atr <= 0:
        return

    buy_checks = [
        h["close"] > h["ema50"],
        h["st"] == 1,
        c["ema9"] > c["ema15"],
        price > c["ema50"],
        price > c["vwap"],
        c["macd"] > c["macd_sig"],
        c["st"] == 1,
        50 < c["rsi"] < 72,
        c["adx"] >= 20,
        c["obv"] > c["obv_ema"],
        price > c["bb_mid"],
        c["volume"] > c["vol_ma20"]
    ]
    sell_checks = [
        h["close"] < h["ema50"],
        h["st"] == -1,
        c["ema9"] < c["ema15"],
        price < c["ema50"],
        price < c["vwap"],
        c["macd"] < c["macd_sig"],
        c["st"] == -1,
        28 < c["rsi"] < 50,
        c["adx"] >= 20,
        c["obv"] < c["obv_ema"],
        price < c["bb_mid"],
        c["volume"] > c["vol_ma20"]
    ]

    buy_pct = (sum(buy_checks) / len(buy_checks)) * 100
    sell_pct = (sum(sell_checks) / len(sell_checks)) * 100

    if mtf_side == "BUY" and buy_pct >= MIN_CONFLUENCE_PCT:
        side, pct, emoji = "BUY", buy_pct, "🟢"
    elif mtf_side == "SELL" and sell_pct >= MIN_CONFLUENCE_PCT:
        side, pct, emoji = "SELL", sell_pct, "🔴"
    else:
        return

    # 1) SMC / ICT triggers check
    smc_triggers = detect_smc_patterns(df, side)
    if len(smc_triggers) < MIN_SMC_TRIGGERS:
        return

    # 2) Support/Resistance + Candlestick confirmation check
    sr_ok, support, resistance, sr_candles = detect_sr_and_candle(df, side)
    if not sr_ok:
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
        f"{emoji} <b>[BOT 5: SMC + S/R CONFIRMED] ({state['daily_count']+1}/{MAX_DAILY_SIGNALS})</b>\n"
        f"<b>Pair:</b> {pair_lbl} | <b>Signal:</b> {side}\n"
        f"<b>Confluence:</b> {pct:.0f}% | <b>MTF:</b> 4/4 (4h/1h/30m/15m)\n"
        f"<b>BTC 1H Filter:</b> {btc_trend}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📍 <b>Entry:</b> {price:.6g}\n"
        f"🛑 <b>Stop Loss (2.0x ATR):</b> {sl:.6g}\n"
        f"🎯 <b>T1 (1.5R - Move SL to BE):</b> {t1:.6g}\n"
        f"🎯 <b>T2 (2.5R):</b> {t2:.6g}\n"
        f"🎯 <b>T3 (3.5R):</b> {t3:.6g}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📊 <b>S/R Zone:</b> {sr_label} | <b>Candle:</b> {', '.join(sr_candles)}\n"
        f"🧠 <b>SMC/Pattern ({len(smc_triggers)}):</b> {', '.join(smc_triggers)}\n"
        f"RSI: {c['rsi']:.1f} | ADX: {c['adx']:.1f} | ⏰ {now_ist().strftime('%d-%b %I:%M %p IST')}"
    )
    send_telegram(msg)
    state["daily_count"] += 1
    state["cooldowns"][sym] = time.time()


def main():
    state = load_state()
    btc_trend = get_btc_trend()
    logging.info("BTC 1H: %s | Sent Today: %d/%d | Scanning Top %d Coins", btc_trend, state["daily_count"], MAX_DAILY_SIGNALS, len(TOP_COINS))

    for sym in TOP_COINS:
        if state["daily_count"] >= MAX_DAILY_SIGNALS:
            break
        try:
            dfs = {tf: add_indicators(fetch_ohlcv(sym, tf, limit=220 if tf == TIMEFRAME else 120)) for tf in MTF_TIMEFRAMES}
            check_confirmed_signal(sym, dfs, btc_trend, state)
        except Exception as e:
            logging.error("Error on %s: %s", sym, e)

    save_state(state)


if __name__ == "__main__":
    main()
