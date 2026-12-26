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
# [BOT 5: PURE SMC + ICT + S/R RETEST + TOP INDICATORS SNIPER]
# Top 30 Coins | 4/4 MTF Structure (4h/1h/30m/15m) | BTC 1H Filter
# S/R Retest + Candle Power + OB/FVG/BOS/CHoCH + EMA50/200/RSI/ADX/MACD/POC
# 95%+ Strict Confirmation | Protected SL | T1 1.5R | T2 2.5R | T3 3.5R
# ============================================================

TELEGRAM_BOT_TOKEN = (os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN") or "9129289068:AAGZaRSJkVKZaijXTyOZOok0OCVdZCNjzxk").strip()
TELEGRAM_CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "8614440597").strip()

STATE_FILE = "crypto_reversal_state.json"
IST = timezone(timedelta(hours=5, minutes=30))

TIMEFRAME = "15m"
MTF_TIMEFRAMES = ["4h", "1h", "30m", "15m"]
HTF_TIMEFRAME = "1h"

MAX_DAILY_SIGNALS = 4        # Din mein max 4 ultra-confirm trades
COOLDOWN_MINUTES = 240       # Same coin 4 ghante block
SL_ATR_MULT = 2.2            # Protected SL (2.2x ATR + Swing buffer)
RR_TARGETS = (1.5, 2.5, 3.5) # T1 (Move SL to BE), T2, T3
MIN_CONFLUENCE_PCT = 95.0    # 95%+ strict filter
SR_LOOKBACK = 40             # Support/Resistance lookback candles
SR_TOLERANCE_PCT = 0.008     # 0.8% S/R retest zone range
MIN_ADX = 18.0               # Choppy/sideways filter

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


# ================= DATA + TOP INDICATORS =================
def fetch_ohlcv(symbol, tf=TIMEFRAME, limit=220):
    bars = exchange.fetch_ohlcv(symbol, timeframe=tf, limit=limit)
    df = pd.DataFrame(bars, columns=["t", "open", "high", "low", "close", "volume"])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna().reset_index(drop=True)

    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]

    # ATR (14)
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()

    # Volume MA (20)
    df["vol_ma20"] = v.rolling(20).mean()

    # EMAs (Trend confirmation)
    df["ema21"] = c.ewm(span=21, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()
    df["ema200"] = c.ewm(span=200, adjust=False).mean()

    # RSI (14)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    # MACD (12, 26, 9)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_sig"] = df["macd"].ewm(span=9, adjust=False).mean()

    # ADX (14)
    plus_dm = (h - h.shift(1)).clip(lower=0)
    minus_dm = (l.shift(1) - l).clip(lower=0)
    plus_dm = np.where(plus_dm > minus_dm, plus_dm, 0.0)
    minus_dm = np.where(minus_dm > plus_dm, minus_dm, 0.0)
    tr14 = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    pdi = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / tr14
    mdi = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / tr14
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=1/14, adjust=False).mean()

    # VWAP (rolling 48)
    tp = (h + l + c) / 3.0
    df["vwap"] = (tp * v).rolling(48).sum() / v.rolling(48).sum().replace(0, np.nan)

    return df


# ================= MARKET STRUCTURE (HH/HL/LH/LL) =================
def get_structure_bias(df, lookback=24):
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
        return 1
    if (lh and ll) or (price < eq and (lh or ll)):
        return -1
    return 0


def get_btc_1h_structure():
    try:
        df = fetch_ohlcv("BTC/USDT", HTF_TIMEFRAME, limit=120)
        b = get_structure_bias(df, lookback=24)
        return "BULLISH" if b == 1 else ("BEARISH" if b == -1 else "NEUTRAL")
    except Exception as e:
        logging.warning("BTC 1H structure error: %s", e)
        return "NEUTRAL"


# ================= VOLUME PROFILE POC & S/R RETEST =================
def get_poc_level(df, lookback=60, bins=20):
    recent = df.iloc[-(lookback + 2):-2]
    hist, bin_edges = np.histogram(recent["close"], bins=bins, weights=recent["volume"])
    max_idx = np.argmax(hist)
    return float((bin_edges[max_idx] + bin_edges[max_idx + 1]) / 2.0)


def get_support_resistance(df, lookback=SR_LOOKBACK):
    recent = df.iloc[-(lookback + 2):-2]
    return float(recent["low"].min()), float(recent["high"].max())


# ================= SMC / ICT / RETEST / CANDLE POWER ENGINE =================
def detect_smc_setups(df, side):
    c = df.iloc[-2]
    p1 = df.iloc[-3]
    p2 = df.iloc[-4]
    recent = df.iloc[-26:-2]

    body = abs(c["close"] - c["open"])
    rng = max(c["high"] - c["low"], 1e-9)
    body_pct = (body / rng) * 100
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

    # 2. Fair Value Gap (FVG) & Retest
    bull_fvg = any(df["low"].iloc[i] > df["high"].iloc[i - 2] for i in range(-8, -1))
    bear_fvg = any(df["high"].iloc[i] < df["low"].iloc[i - 2] for i in range(-8, -1))

    # 3. Order Block (OB) Presence + Mitigation / Retest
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

    # 4. Break of Structure (BOS / CHoCH / MSS)
    bull_bos = price > float(recent["high"].iloc[:-4].max())
    bear_bos = price < float(recent["low"].iloc[:-4].min())

    # 5. Rising Channel / Bull Flag mini-check
    win = df.iloc[-30:-1]
    x = np.arange(len(win))
    h_slope = np.polyfit(x, win["high"].values, 1)[0]
    l_slope = np.polyfit(x, win["low"].values, 1)[0]
    rising_ch = h_slope > 0 and l_slope > 0
    bull_flag = h_slope < 0 and l_slope < 0 and price > p1["high"]

    candle_names = []
    if side == "BUY":
        # Support / Retest Zone Confirmation
        at_sr_retest = (abs(c["low"] - support) / max(support, 1e-9) <= SR_TOLERANCE_PCT) or (c["low"] <= support and price > support) or (c["low"] <= c["ema50"] * 1.005 and price > c["ema50"])
        if lower_wick >= 2.0 * max(body, 1e-9) and upper_wick <= rng * 0.28 and c["close"] >= c["open"]:
            candle_names.append("Hammer/PinBar")
        if p1["close"] < p1["open"] and c["close"] > c["open"] and c["close"] >= p1["open"] and c["open"] <= p1["close"]:
            candle_names.append("Bullish Engulfing")
        if p2["close"] < p2["open"] and abs(p1["close"] - p1["open"]) < abs(p2["close"] - p2["open"]) * 0.5 and c["close"] > c["open"]:
            candle_names.append("Morning Star")
        if body_pct >= 60 and c["close"] > c["open"] and upper_wick <= rng * 0.15:
            candle_names.append("Strong Bullish Power")

        ind_ok = (c["adx"] >= MIN_ADX) and (42 <= c["rsi"] <= 70) and (c["macd"] >= c["macd_sig"]) and (price >= c["vwap"])
        trend_ok = price >= c["ema50"] and c["ema50"] >= c["ema200"] * 0.995

        checks = [
            ssl_sweep or ob_bull,                     # 1. SSL Sweep or OB Mitigation
            bull_fvg,                                 # 2. Bullish FVG Present
            bull_bos or (price > p1["high"]),         # 3. BOS / CHoCH / MSS
            at_sr_retest or (price <= eq_level * 1.01),# 4. S/R Retest or Discount Zone
            price >= poc * 0.995,                     # 5. Volume POC Hold
            len(candle_names) > 0,                    # 6. Confirmed Bullish Candle / Power
            c["volume"] > c["vol_ma20"] * 1.15,       # 7. Volume Displacement
            c["close"] > c["open"] and body_pct >= 40,# 8. Clean Bullish Body (No Weak Wick)
            ind_ok,                                   # 9. ADX + RSI + MACD + VWAP
            trend_ok or rising_ch or bull_flag,       # 10. EMA50/200 / Channel / Bull Flag
        ]
        triggers = [t for ok, t in [
            (ssl_sweep, "SSL Sweep"), (ob_bull, "OB Retest"), (bull_fvg, "Bull FVG"),
            (bull_bos, "BOS/MSS"), (at_sr_retest, "Support Retest"),
            (rising_ch, "Rising Channel"), (bull_flag, "Bull Flag"),
            (price >= poc * 0.995, "POC Hold")
        ] if ok]
    else:
        # Resistance / Support-turned-Resistance Retest Confirmation
        at_sr_retest = (abs(c["high"] - resistance) / max(resistance, 1e-9) <= SR_TOLERANCE_PCT) or (c["high"] >= resistance and price < resistance) or (c["high"] >= c["ema50"] * 0.995 and price < c["ema50"])
        if upper_wick >= 2.0 * max(body, 1e-9) and lower_wick <= rng * 0.28 and c["close"] <= c["open"]:
            candle_names.append("Shooting Star/PinBar")
        if p1["close"] > p1["open"] and c["close"] < c["open"] and c["close"] <= p1["open"] and c["open"] >= p1["close"]:
            candle_names.append("Bearish Engulfing")
        if p2["close"] > p2["open"] and abs(p1["close"] - p1["open"]) < abs(p2["close"] - p2["open"]) * 0.5 and c["close"] < c["open"]:
            candle_names.append("Evening Star")
        if body_pct >= 60 and c["close"] < c["open"] and lower_wick <= rng * 0.15:
            candle_names.append("Strong Bearish Power")

        ind_ok = (c["adx"] >= MIN_ADX) and (30 <= c["rsi"] <= 58) and (c["macd"] <= c["macd_sig"]) and (price <= c["vwap"])
        trend_ok = price <= c["ema50"] and c["ema50"] <= c["ema200"] * 1.005

        checks = [
            bsl_sweep or ob_bear,                     # 1. BSL Sweep or OB Mitigation
            bear_fvg,                                 # 2. Bearish FVG Present
            bear_bos or (price < p1["low"]),          # 3. BOS / CHoCH / MSS
            at_sr_retest or (price >= eq_level * 0.99),# 4. S/R Retest or Premium Zone
            price <= poc * 1.005,                     # 5. Volume POC Reject
            len(candle_names) > 0,                    # 6. Confirmed Bearish Candle / Power
            c["volume"] > c["vol_ma20"] * 1.15,       # 7. Volume Displacement
            c["close"] < c["open"] and body_pct >= 40,# 8. Clean Bearish Body (No Weak Wick)
            ind_ok,                                   # 9. ADX + RSI + MACD + VWAP
            trend_ok,                                 # 10. EMA50/200 Bearish Trend
        ]
        triggers = [t for ok, t in [
            (bsl_sweep, "BSL Sweep"), (ob_bear, "OB Retest"), (bear_fvg, "Bear FVG"),
            (bear_bos, "BOS/CHoCH"), (at_sr_retest, "Resistance Retest"),
            (price <= poc * 1.005, "POC Reject")
        ] if ok]

    pct = (sum(checks) / len(checks)) * 100
    return pct, triggers, candle_names, ob_zone, poc, support, resistance


# ================= MAIN SCANNER =================
def check_confirmed_signal(sym, dfs, btc_trend, state):
    if state["daily_count"] >= MAX_DAILY_SIGNALS:
        return
    if (time.time() - state["cooldowns"].get(sym, 0)) < COOLDOWN_MINUTES * 60:
        return

    biases = [get_structure_bias(dfs[tf]) for tf in MTF_TIMEFRAMES]
    if all(b == 1 for b in biases):
        side, emoji = "BUY", "🟢"
    elif all(b == -1 for b in biases):
        side, emoji = "SELL", "🔴"
    else:
        return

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

    # Protected SL: max of 2.2x ATR OR recent swing low/high buffer
    sw_low = float(df["low"].iloc[-12:-1].min())
    sw_high = float(df["high"].iloc[-12:-1].max())
    if side == "BUY":
        sl_struct = sw_low - 0.3 * atr
        risk = max(price - sl_struct, atr * SL_ATR_MULT)
        sl = price - risk
        t1, t2, t3 = price + risk * RR_TARGETS[0], price + risk * RR_TARGETS[1], price + risk * RR_TARGETS[2]
        sr_label = f"Support {support:.6g}"
    else:
        sl_struct = sw_high + 0.3 * atr
        risk = max(sl_struct - price, atr * SL_ATR_MULT)
        sl = price + risk
        t1, t2, t3 = price - risk * RR_TARGETS[0], price - risk * RR_TARGETS[1], price - risk * RR_TARGETS[2]
        sr_label = f"Resistance {resistance:.6g}"

    pair_lbl = f"{sym} (GOLD)" if sym in ("PAXG/USDT", "XAUT/USDT") else sym
    msg = (
        f"{emoji} <b>[BOT 5: SMC + ICT + RETEST PRO] ({state['daily_count']+1}/{MAX_DAILY_SIGNALS})</b>\n"
        f"<b>Pair:</b> {pair_lbl} | <b>Signal:</b> {side}\n"
        f"<b>Confluence:</b> {pct:.0f}% | <b>MTF Structure:</b> 4/4 (4h/1h/30m/15m)\n"
        f"<b>BTC 1H Structure:</b> {btc_trend}\n"
        f"<b>RSI:</b> {c['rsi']:.1f} | <b>ADX:</b> {c['adx']:.1f} | <b>EMA50/200:</b> OK\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📍 <b>Entry:</b> {price:.6g}\n"
        f"🛑 <b>Protected SL (2.2x ATR/Swing):</b> {sl:.6g}\n"
        f"🎯 <b>T1 (1.5R - Move SL to BE):</b> {t1:.6g}\n"
        f"🎯 <b>T2 (2.5R):</b> {t2:.6g}\n"
        f"🎯 <b>T3 (3.5R):</b> {t3:.6g}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📊 <b>Zone:</b> {sr_label} | <b>POC:</b> {poc:.6g} | <b>OB:</b> {ob_zone}\n"
        f"🕯️ <b>Candle:</b> {', '.join(candles)}\n"
        f"🧠 <b>SMC / Retest ({len(triggers)}):</b> {', '.join(triggers)}\n"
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
            dfs = {tf: fetch_ohlcv(sym, tf, limit=220) for tf in MTF_TIMEFRAMES}
            check_confirmed_signal(sym, dfs, btc_trend, state)
            time.sleep(0.4)
        except Exception as e:
            logging.error("Error on %s: %s", sym, e)

    save_state(state)


if __name__ == "__main__":
    main()
