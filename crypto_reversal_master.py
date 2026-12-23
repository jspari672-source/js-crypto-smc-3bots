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
# [BOT 5: MTF + REVERSAL MASTER PRO]
# Top 15 Coins | 95%+ Confluence | Max 4 Trades/Day
# Live Position Tracker: BUY -> T1/T3 Hit -> REVERSAL SELL
# ============================================================

TELEGRAM_BOT_TOKEN = (os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN") or "9129289068:AAGZaRSJkVKZaijXTyOZOok0OCVdZCNjzxk").strip()
TELEGRAM_CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "8614440597").strip()

STATE_FILE = "crypto_reversal_state.json"
IST = timezone(timedelta(hours=5, minutes=30))

TIMEFRAME = "15m"
HTF_TIMEFRAME = "1h"
MAX_DAILY_SIGNALS = 4        # Din mein 2 se 4 trades max
COOLDOWN_MINUTES = 180       # Same direction ke liye 3 ghante block
SL_ATR_MULT = 2.0            # Wide SL (2.0x ATR)
RR_TARGETS = (1.5, 2.5, 3.5) # T1, T2, T3
MIN_CONFLUENCE_PCT = 95.0    # 95%+ strict filter

# Sirf Top 15 High-Volume Coins
TOP_COINS = [
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT",
    "OP/USDT", "AVAX/USDT", "LINK/USDT", "SUI/USDT", "ARB/USDT",
    "NEAR/USDT", "DOGE/USDT", "ADA/USDT", "APT/USDT", "INJ/USDT"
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
                data.setdefault("active_trades", {})
                data.setdefault("cooldowns", {})
                data.setdefault("daily_date", today)
                data.setdefault("daily_count", 0)
                if data["daily_date"] != today:
                    data["daily_date"] = today
                    data["daily_count"] = 0
                return data
        except Exception:
            pass
    return {"active_trades": {}, "cooldowns": {}, "daily_date": today, "daily_count": 0}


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

    # EMAs
    for p in (9, 15, 50, 200):
        df[f"ema{p}"] = c.ewm(span=p, adjust=False).mean()

    # VWAP
    tp = (h + l + c) / 3
    df["vwap"] = (tp * v).rolling(96, min_periods=1).sum() / v.rolling(96, min_periods=1).sum().replace(0, np.nan)

    # MACD
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    df["macd"] = e12 - e26
    df["macd_sig"] = df["macd"].ewm(span=9, adjust=False).mean()

    # RSI (14)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    # ATR (14) & ADX (14)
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

    # Supertrend (10, 3)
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

    # Bollinger Bands & Volume
    df["bb_mid"] = c.rolling(20).mean()
    df["vol_ma20"] = v.rolling(20).mean()
    df["obv"] = (np.sign(c.diff()).fillna(0) * v).cumsum()
    df["obv_ema"] = df["obv"].ewm(span=20, adjust=False).mean()

    return df


def get_btc_trend():
    df = add_indicators(fetch_ohlcv("BTC/USDT", HTF_TIMEFRAME, limit=120))
    c = df.iloc[-2]
    if c["close"] > c["ema50"] and c["st"] == 1:
        return "BULLISH"
    elif c["close"] < c["ema50"] and c["st"] == -1:
        return "BEARISH"
    return "NEUTRAL"


# ================= LIVE REVERSAL TRACKER =================
def check_reversal_on_active_trade(sym, trade, df, state):
    """
    BUY ka T1/T3 hit hone ke baad agar price high se reject ho aur 3 conditions match karein:
    1) Strong Red Rejection Candle
    2) RSI overbought se neeche drop
    3) Bearish Volume Spike
    -> Seedha [REVERSAL SELL] alert! (Aur same SELL -> REVERSAL BUY ke liye)
    """
    if state["daily_count"] >= MAX_DAILY_SIGNALS:
        return False

    c = df.iloc[-2]
    prev = df.iloc[-3]
    price = float(c["close"])
    high = float(c["high"])
    low = float(c["low"])
    atr = float(c["atr"])
    if np.isnan(atr) or atr <= 0:
        return False

    side = trade["side"]
    t1, t3 = trade["t1"], trade["t3"]

    # Step 1: Update peak & target hit flags
    if side == "BUY":
        trade["peak"] = max(trade.get("peak", trade["entry"]), high)
        if high >= t1:
            trade["t1_hit"] = True
        if high >= t3:
            trade["t3_hit"] = True
    else:
        trade["peak"] = min(trade.get("peak", trade["entry"]), low)
        if low <= t1:
            trade["t1_hit"] = True
        if low <= t3:
            trade["t3_hit"] = True

    # Step 2: Agar target hit ho chuka hai, tabhi reversal check karo
    if not (trade.get("t1_hit") or trade.get("t3_hit")):
        return False

    target_label = "T3" if trade.get("t3_hit") else "T1"
    vol_ok = c["volume"] > 1.1 * c["vol_ma20"]

    if side == "BUY":
        red_reject = c["close"] < c["open"] and c["close"] < prev["low"] and price < trade["peak"] * 0.996
        rsi_drop = prev["rsi"] >= 62 and c["rsi"] < prev["rsi"]
        if red_reject and rsi_drop and vol_ok:
            risk = atr * SL_ATR_MULT
            sl = max(trade["peak"] + atr * 0.3, price + risk)
            rt1, rt2, rt3 = price - risk * 1.5, price - risk * 2.5, price - risk * 3.5

            msg = (
                f"🔴 <b>[BOT 5: REVERSAL SELL] {sym}</b>\n"
                f"Pehle BUY <b>{target_label} Hit ✅</b> → Ab <b>{trade['peak']:.6g}</b> High se reject!\n"
                f"━━━━━━━━━━━━━━━━━━\n"
                f"📍 <b>Entry:</b> {price:.6g}\n"
                f"🛑 <b>Stop Loss (2.0x ATR):</b> {sl:.6g}\n"
                f"🎯 <b>T1 (1.5R - Move SL to BE):</b> {rt1:.6g}\n"
                f"🎯 <b>T2 (2.5R):</b> {rt2:.6g}\n"
                f"🎯 <b>T3 (3.5R):</b> {rt3:.6g}\n"
                f"━━━━━━━━━━━━━━━━━━\n"
                f"✅ <b>3/3 Reversal Confirm:</b> Red Rejection + RSI Drop ({prev['rsi']:.1f}→{c['rsi']:.1f}) + Vol Spike\n"
                f"⏰ {now_ist().strftime('%d-%b %I:%M %p IST')}"
            )
            send_telegram(msg)
            state["daily_count"] += 1
            state["active_trades"][sym] = {
                "side": "SELL", "entry": price, "sl": sl,
                "t1": rt1, "t2": rt2, "t3": rt3,
                "peak": low, "t1_hit": False, "t3_hit": False, "ts": time.time()
            }
            return True

    else:  # SELL -> REVERSAL BUY
        green_reject = c["close"] > c["open"] and c["close"] > prev["high"] and price > trade["peak"] * 1.004
        rsi_rise = prev["rsi"] <= 38 and c["rsi"] > prev["rsi"]
        if green_reject and rsi_rise and vol_ok:
            risk = atr * SL_ATR_MULT
            sl = min(trade["peak"] - atr * 0.3, price - risk)
            rt1, rt2, rt3 = price + risk * 1.5, price + risk * 2.5, price + risk * 3.5

            msg = (
                f"🟢 <b>[BOT 5: REVERSAL BUY] {sym}</b>\n"
                f"Pehle SELL <b>{target_label} Hit ✅</b> → Ab <b>{trade['peak']:.6g}</b> Low se bounce!\n"
                f"━━━━━━━━━━━━━━━━━━\n"
                f"📍 <b>Entry:</b> {price:.6g}\n"
                f"🛑 <b>Stop Loss (2.0x ATR):</b> {sl:.6g}\n"
                f"🎯 <b>T1 (1.5R - Move SL to BE):</b> {rt1:.6g}\n"
                f"🎯 <b>T2 (2.5R):</b> {rt2:.6g}\n"
                f"🎯 <b>T3 (3.5R):</b> {rt3:.6g}\n"
                f"━━━━━━━━━━━━━━━━━━\n"
                f"✅ <b>3/3 Reversal Confirm:</b> Green Bounce + RSI Rise ({prev['rsi']:.1f}→{c['rsi']:.1f}) + Vol Spike\n"
                f"⏰ {now_ist().strftime('%d-%b %I:%M %p IST')}"
            )
            send_telegram(msg)
            state["daily_count"] += 1
            state["active_trades"][sym] = {
                "side": "BUY", "entry": price, "sl": sl,
                "t1": rt1, "t2": rt2, "t3": rt3,
                "peak": high, "t1_hit": False, "t3_hit": False, "ts": time.time()
            }
            return True

    return False


# ================= 95%+ MTF CONFLUENCE SCANNER =================
def check_fresh_signal(sym, df, htf, btc_trend, state):
    if state["daily_count"] >= MAX_DAILY_SIGNALS:
        return
    if (time.time() - state["cooldowns"].get(sym, 0)) < COOLDOWN_MINUTES * 60:
        return

    c = df.iloc[-2]
    h = htf.iloc[-2]
    price = float(c["close"])
    atr = float(c["atr"])
    if np.isnan(atr) or atr <= 0:
        return

    buy_checks = [
        btc_trend == "BULLISH",
        h["close"] > h["ema50"],
        h["st"] == 1,
        c["ema9"] > c["ema15"],
        price > c["ema50"],
        price > c["vwap"],
        c["macd"] > c["macd_sig"],
        c["st"] == 1,
        50 < c["rsi"] < 75,
        c["adx"] >= 20,
        c["obv"] > c["obv_ema"],
        price > c["bb_mid"],
        c["volume"] > c["vol_ma20"]
    ]
    sell_checks = [
        btc_trend == "BEARISH",
        h["close"] < h["ema50"],
        h["st"] == -1,
        c["ema9"] < c["ema15"],
        price < c["ema50"],
        price < c["vwap"],
        c["macd"] < c["macd_sig"],
        c["st"] == -1,
        25 < c["rsi"] < 50,
        c["adx"] >= 20,
        c["obv"] < c["obv_ema"],
        price < c["bb_mid"],
        c["volume"] > c["vol_ma20"]
    ]

    buy_pct = (sum(buy_checks) / len(buy_checks)) * 100
    sell_pct = (sum(sell_checks) / len(sell_checks)) * 100

    if buy_pct >= MIN_CONFLUENCE_PCT:
        side, pct, emoji = "BUY", buy_pct, "🟢"
        risk = atr * SL_ATR_MULT
        sl = price - risk
        t1, t2, t3 = price + risk * RR_TARGETS[0], price + risk * RR_TARGETS[1], price + risk * RR_TARGETS[2]
    elif sell_pct >= MIN_CONFLUENCE_PCT:
        side, pct, emoji = "SELL", sell_pct, "🔴"
        risk = atr * SL_ATR_MULT
        sl = price + risk
        t1, t2, t3 = price - risk * RR_TARGETS[0], price - risk * RR_TARGETS[1], price - risk * RR_TARGETS[2]
    else:
        return

    msg = (
        f"{emoji} <b>[BOT 5: MTF + REVERSAL MASTER] ({state['daily_count']+1}/{MAX_DAILY_SIGNALS})</b>\n"
        f"<b>Pair:</b> {sym} | <b>Signal:</b> {side}\n"
        f"<b>Confidence:</b> {pct:.0f}% | <b>BTC 1H:</b> {btc_trend}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📍 <b>Entry:</b> {price:.6g}\n"
        f"🛑 <b>Stop Loss (2.0x ATR):</b> {sl:.6g}\n"
        f"🎯 <b>T1 (1.5R - Move SL to BE):</b> {t1:.6g}\n"
        f"🎯 <b>T2 (2.5R):</b> {t2:.6g}\n"
        f"🎯 <b>T3 (3.5R):</b> {t3:.6g}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"RSI: {c['rsi']:.1f} | ADX: {c['adx']:.1f} | ⏰ {now_ist().strftime('%d-%b %I:%M %p IST')}\n"
        f"💡 <i>T1/T3 hit ke baad bot isi coin mein Reversal track karega!</i>"
    )
    send_telegram(msg)
    state["daily_count"] += 1
    state["cooldowns"][sym] = time.time()
    state["active_trades"][sym] = {
        "side": side, "entry": price, "sl": sl,
        "t1": t1, "t2": t2, "t3": t3,
        "peak": price, "t1_hit": False, "t3_hit": False, "ts": time.time()
    }


def main():
    state = load_state()
    btc_trend = get_btc_trend()
    logging.info("BTC 1H: %s | Sent Today: %d/%d", btc_trend, state["daily_count"], MAX_DAILY_SIGNALS)

    for sym in TOP_COINS:
        try:
            df = add_indicators(fetch_ohlcv(sym, TIMEFRAME, limit=220))
            htf = add_indicators(fetch_ohlcv(sym, HTF_TIMEFRAME, limit=120))

            # 1) Agar active trade chal raha hai, pehle Reversal check karo
            if sym in state["active_trades"]:
                reversed_sent = check_reversal_on_active_trade(sym, state["active_trades"][sym], df, state)
                if reversed_sent:
                    continue

            # 2) Warna fresh 95%+ MTF signal check karo
            check_fresh_signal(sym, df, htf, btc_trend, state)
        except Exception as e:
            logging.error("Error on %s: %s", sym, e)

    save_state(state)


if __name__ == "__main__":
    main()
