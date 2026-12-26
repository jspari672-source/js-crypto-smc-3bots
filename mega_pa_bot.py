import os
import json
import time
import logging
from pathlib import Path
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor

import ccxt
import numpy as np
import pandas as pd
import requests

# ============================================================
# [BOT 3: CHANDELIER + VORTEX + KELTNER + SMC + RETEST PRO]
# Unique Core Indicators + Patterns + S/R Retest + Fib 0.5-0.618
# Top 40 Pairs | 4/4 MTF (4h/1h/30m/15m) | BTC 1h Filter | 95%+
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
STATE_FILE = BASE_DIR / "mega_pa_state.json"

TOKEN = (os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or "9129289068:AAGZaRSJkVKZaijXTyOZOok0OCVdZCNjzxk").strip()
CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or "8614440597").strip()

IST = timezone(timedelta(hours=5, minutes=30))

TIMEFRAME_ENTRY = "15m"
MTF_TIMEFRAMES = ["4h", "1h", "30m", "15m"]
BTC_FILTER_TF = "1h"

MAX_DAILY_SIGNALS = 4        # Quality over quantity
MAX_OPEN_TRADES = 2
COOLDOWN_MINUTES = 180
CONFIRM_PCT = 95.0           # 95%+ strict confirmation
RISK_REWARD = (1.5, 2.5, 3.5)
SL_BUFFER_ATR = 2.0
MIN_VOL_RATIO = 1.25         # Institutional volume confirmation

PAIRS = [
    "BTC/USDT","ETH/USDT","SOL/USDT","BNB/USDT","XRP/USDT","ADA/USDT","AVAX/USDT","DOGE/USDT",
    "DOT/USDT","LINK/USDT","MATIC/USDT","TON/USDT","SHIB/USDT","LTC/USDT","BCH/USDT","UNI/USDT",
    "ATOM/USDT","ETC/USDT","XLM/USDT","FIL/USDT","APT/USDT","ARB/USDT","OP/USDT","SUI/USDT",
    "NEAR/USDT","INJ/USDT","TIA/USDT","SEI/USDT","RUNE/USDT","AAVE/USDT","MKR/USDT","LDO/USDT",
    "FET/USDT","RNDR/USDT","AR/USDT","PEPE/USDT","WIF/USDT","BONK/USDT","FLOKI/USDT","ORDI/USDT"
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

EXCHANGES = [
    ("KuCoin", ccxt.kucoinfutures({"enableRateLimit": True, "timeout": 12000})),
    ("OKX", ccxt.okx({"enableRateLimit": True, "timeout": 12000, "options": {"defaultType": "swap"}})),
    ("Binance", ccxt.binanceusdm({"enableRateLimit": True, "timeout": 12000})),
]


def now():
    return datetime.now(IST)


def default_state():
    return {"date": now().strftime("%Y-%m-%d"), "daily_signals": 0, "cooldowns": {}, "open_trades": []}


def load_state():
    if not STATE_FILE.exists():
        return default_state()
    try:
        s = json.loads(STATE_FILE.read_text())
        base = default_state()
        base.update(s)
        if base["date"] != now().strftime("%Y-%m-%d"):
            base["date"] = now().strftime("%Y-%m-%d")
            base["daily_signals"] = 0
        return base
    except Exception:
        return default_state()


def save_state(s):
    STATE_FILE.write_text(json.dumps(s, indent=2, default=str))


def telegram(msg):
    print(msg)
    if not TOKEN or not CHAT_ID:
        logging.warning("Telegram credentials missing!")
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TOKEN}/sendMessage",
            json={"chat_id": CHAT_ID, "text": msg, "parse_mode": "HTML"},
            timeout=15
        )
    except Exception as e:
        logging.error("TG: %s", e)


def _map(ex, sym):
    return sym.replace("/USDT", "/USDT:USDT") if ex in ("KuCoin", "OKX") else sym


def fetch_ohlcv(sym, tf, limit=200, pref=None):
    ordered = EXCHANGES if not pref else [x for x in EXCHANGES if x[0] == pref] + [x for x in EXCHANGES if x[0] != pref]
    for ex_name, ex in ordered:
        try:
            raw = ex.fetch_ohlcv(_map(ex_name, sym), timeframe=tf, limit=limit)
            if not raw or len(raw) < 80:
                continue
            df = pd.DataFrame(raw, columns=["t", "open", "high", "low", "close", "volume"])
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.dropna().reset_index(drop=True).iloc[:-1]  # Sirf closed candle
            if len(df) >= 60:
                return df, ex_name
        except Exception:
            continue
    return None, None


# ================= UNIQUE INDICATORS (ZERO OVERLAP) =================
def calc_kama(close, n=10, fast=2, slow=30):
    change = close.diff(n).abs()
    volatility = close.diff().abs().rolling(n).sum()
    er = (change / volatility.replace(0, np.nan)).fillna(0)
    fast_sc = 2 / (fast + 1)
    slow_sc = 2 / (slow + 1)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
    kama = np.zeros(len(close))
    kama[0] = close.iloc[0]
    for i in range(1, len(close)):
        kama[i] = kama[i - 1] + sc.iloc[i] * (close.iloc[i] - kama[i - 1])
    return pd.Series(kama, index=close.index)


def add_unique_indicators(df):
    df = df.copy()
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]

    # 1. True Range & ATR (14)
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()

    # 2. Chandelier Exit (22, 3.0)
    atr22 = tr.ewm(alpha=1/22, adjust=False).mean()
    df["ch_long"] = h.rolling(22).max() - 3.0 * atr22
    df["ch_short"] = l.rolling(22).min() + 3.0 * atr22

    # 3. Vortex Indicator (14)
    vm_plus = (h - l.shift(1)).abs().rolling(14).sum()
    vm_minus = (l - h.shift(1)).abs().rolling(14).sum()
    tr14_sum = tr.rolling(14).sum().replace(0, np.nan)
    df["vi_plus"] = vm_plus / tr14_sum
    df["vi_minus"] = vm_minus / tr14_sum

    # 4. Keltner Channel (20, 1.5)
    df["kc_mid"] = c.ewm(span=20, adjust=False).mean()
    df["kc_up"] = df["kc_mid"] + 1.5 * df["atr"]
    df["kc_dn"] = df["kc_mid"] - 1.5 * df["atr"]

    # 5. Elder Force Index (13)
    efi_raw = (c - c.shift(1)) * v
    df["efi"] = efi_raw.ewm(span=13, adjust=False).mean()

    # 6. Kaufman Adaptive Moving Average (KAMA 10)
    df["kama"] = calc_kama(c, n=10)

    # 7. Heikin-Ashi Candles
    ha_c = ((o + h + l + c) / 4).values
    ha_o = np.zeros(len(df))
    ha_o[0] = (o.iloc[0] + c.iloc[0]) / 2
    for i in range(1, len(df)):
        ha_o[i] = (ha_o[i - 1] + ha_c[i - 1]) / 2
    df["ha_c"] = ha_c
    df["ha_o"] = ha_o

    # 8. Structural S/R Levels & Volume Ratio (20-candle)
    df["rng_high"] = h.rolling(20).max().shift(1)
    df["rng_low"] = l.rolling(20).min().shift(1)
    df["vol_ma"] = v.rolling(20).mean()
    df["vol_ratio"] = v / df["vol_ma"].replace(0, np.nan)

    return df


# ================= CANDLESTICK PATTERNS (SINGLE / TWO / THREE) =================
def detect_candle_patterns(df, is_long):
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
    tol = c1["close"] * 0.0015

    if is_long:
        if lw1 >= 2.0 * max(b1, r1 * 0.05) and uw1 <= r1 * 0.25:
            tags.append("Hammer")
        if b1 >= r1 * 0.78 and is_bull(c1):
            tags.append("Bullish Marubozu")
        if is_bear(c2) and is_bull(c1) and c1["open"] <= c2["close"] and c1["close"] >= c2["open"]:
            tags.append("Bullish Engulfing")
        if is_bear(c2) and is_bull(c1) and c1["open"] >= c2["close"] and c1["close"] <= c2["open"]:
            tags.append("Bullish Harami")
        if abs(c1["low"] - c2["low"]) <= tol and is_bear(c2) and is_bull(c1):
            tags.append("Tweezer Bottom")
        if is_bear(c3) and b3 >= r3 * 0.45 and b2 <= r2 * 0.35 and is_bull(c1) and c1["close"] > (c3["open"] + c3["close"]) / 2:
            tags.append("Morning Star")
        if is_bull(c3) and is_bull(c2) and is_bull(c1) and c1["close"] > c2["close"] > c3["close"] and b1 >= r1 * 0.5:
            tags.append("3 White Soldiers")
    else:
        if uw1 >= 2.0 * max(b1, r1 * 0.05) and lw1 <= r1 * 0.25:
            tags.append("Shooting Star")
        if b1 >= r1 * 0.78 and is_bear(c1):
            tags.append("Bearish Marubozu")
        if is_bull(c2) and is_bear(c1) and c1["open"] >= c2["close"] and c1["close"] <= c2["open"]:
            tags.append("Bearish Engulfing")
        if is_bull(c2) and is_bear(c1) and c1["open"] <= c2["close"] and c1["close"] >= c2["open"]:
            tags.append("Bearish Harami")
        if abs(c1["high"] - c2["high"]) <= tol and is_bull(c2) and is_bear(c1):
            tags.append("Tweezer Top")
        if is_bull(c3) and b3 >= r3 * 0.45 and b2 <= r2 * 0.35 and is_bear(c1) and c1["close"] < (c3["open"] + c3["close"]) / 2:
            tags.append("Evening Star")
        if is_bear(c3) and is_bear(c2) and is_bear(c1) and c1["close"] < c2["close"] < c3["close"] and b1 >= r1 * 0.5:
            tags.append("3 Black Crows")

    return tags


# ================= SMC / LIQUIDITY SWEEP / FIB 0.5-0.618 / S/R RETEST =================
def analyze_smc_structure(df, is_long):
    tags = []
    if len(df) < 35:
        return tags
    c1, c2, c3 = df.iloc[-1], df.iloc[-2], df.iloc[-3]
    sw_high = float(df["high"].iloc[-24:-2].max())
    sw_low = float(df["low"].iloc[-24:-2].min())
    rng_hl = max(sw_high - sw_low, 1e-12)
    avg_rng = (df["high"] - df["low"]).iloc[-15:-1].mean()

    if is_long:
        if c1["close"] > sw_high:
            tags.append("BOS/MSS")
        if c1["low"] < sw_low and c1["close"] > sw_low:
            tags.append("SSL Sweep")
        if c3["high"] < c1["low"]:
            tags.append("Bull FVG")
        if c2["close"] < c2["open"] and c1["close"] > c1["open"] and (c1["close"] - c1["open"]) > 1.1 * avg_rng:
            tags.append("Bull OB")
        fib_50 = sw_high - 0.50 * rng_hl
        fib_618 = sw_high - 0.618 * rng_hl
        if fib_618 * 0.995 <= c1["low"] <= fib_50 * 1.005 and c1["close"] > c1["open"]:
            tags.append("Fib 0.5-0.618")
        if c1["low"] <= float(c1["rng_low"]) * 1.005 and c1["close"] > float(c1["rng_low"]):
            tags.append("Support Retest")
        l_vals = df["low"].iloc[-30:-1].values
        if abs(float(np.min(l_vals[:14])) - float(np.min(l_vals[14:]))) / max(float(np.min(l_vals[:14])), 1e-12) < 0.006:
            tags.append("Double Bottom")
    else:
        if c1["close"] < sw_low:
            tags.append("BOS/CHoCH")
        if c1["high"] > sw_high and c1["close"] < sw_high:
            tags.append("BSL Sweep")
        if c3["low"] > c1["high"]:
            tags.append("Bear FVG")
        if c2["close"] > c2["open"] and c1["close"] < c1["open"] and (c1["open"] - c1["close"]) > 1.1 * avg_rng:
            tags.append("Bear OB")
        fib_50 = sw_low + 0.50 * rng_hl
        fib_618 = sw_low + 0.618 * rng_hl
        if fib_50 * 0.995 <= c1["high"] <= fib_618 * 1.005 and c1["close"] < c1["open"]:
            tags.append("Fib 0.5-0.618")
        if c1["high"] >= float(c1["rng_high"]) * 0.995 and c1["close"] < float(c1["rng_high"]):
            tags.append("Resistance Retest")
        h_vals = df["high"].iloc[-30:-1].values
        if abs(float(np.max(h_vals[:14])) - float(np.max(h_vals[14:]))) / max(float(np.max(h_vals[:14])), 1e-12) < 0.006:
            tags.append("Double Top")

    return tags


# ================= MTF BIAS & BTC 1H FILTER =================
def get_tf_bias(df):
    d = add_unique_indicators(df)
    c = d.iloc[-1]
    bull = sum([
        c["vi_plus"] > c["vi_minus"],
        c["close"] > c["kama"],
        c["ha_c"] > c["ha_o"],
    ])
    bear = sum([
        c["vi_minus"] > c["vi_plus"],
        c["close"] < c["kama"],
        c["ha_c"] < c["ha_o"],
    ])
    if bull >= 2:
        return 1
    if bear >= 2:
        return -1
    return 0


def get_btc_1h_trend():
    df, _ = fetch_ohlcv("BTC/USDT", BTC_FILTER_TF, limit=120)
    if df is not None:
        return get_tf_bias(df)
    return 0


# ================= ANALYZER =================
def analyze(symbol, btc_trend):
    dfs = {}
    src = None
    for tf in MTF_TIMEFRAMES:
        df_tf, used_src = fetch_ohlcv(symbol, tf, limit=200 if tf == TIMEFRAME_ENTRY else 100, pref=src)
        if df_tf is None:
            return None
        if not src:
            src = used_src
        dfs[tf] = df_tf

    # 4/4 MTF Alignment (4h, 1h, 30m, 15m)
    biases = [get_tf_bias(dfs[tf]) for tf in MTF_TIMEFRAMES]
    if all(b == 1 for b in biases):
        is_long = True
    elif all(b == -1 for b in biases):
        is_long = False
    else:
        return None

    # Strict BTC 1h 2-Side Trend Filter
    if symbol not in ("BTC/USDT", "PAXG/USDT", "XAUT/USDT"):
        if is_long and btc_trend != 1:
            return None
        if (not is_long) and btc_trend != -1:
            return None

    d15 = add_unique_indicators(dfs[TIMEFRAME_ENTRY])
    c = d15.iloc[-1]
    p = d15.iloc[-2]
    atr = float(c["atr"])
    if np.isnan(atr) or atr <= 0:
        return None

    price = float(c["close"])
    body = abs(float(c["close"]) - float(c["open"]))
    rng = max(float(c["high"]) - float(c["low"]), 1e-9)
    strong_body = (body / rng) >= 0.45

    candles = detect_candle_patterns(d15, is_long)
    smc_tags = analyze_smc_structure(d15, is_long)

    # Compulsory SMC/SR + Candlestick confirmation
    if not (candles and smc_tags):
        return None

    if is_long:
        chks = [
            price > c["ch_long"],                            # 1. Chandelier Exit Bullish
            c["vi_plus"] > c["vi_minus"],                    # 2. Vortex Uptrend
            c["vi_plus"] > p["vi_plus"],                     # 3. Vortex Strengthening
            price > c["kc_mid"],                             # 4. Above Keltner Midline
            price > c["kama"] and c["kama"] > p["kama"],     # 5. Rising KAMA
            c["efi"] > 0 and c["efi"] > p["efi"],            # 6. Elder Force Buying Surge
            c["ha_c"] > c["ha_o"] and p["ha_c"] > p["ha_o"], # 7. 2x Green Heikin-Ashi
            price >= c["rng_high"] * 0.996 or "Support Retest" in smc_tags, # 8. Breakout / Retest
            c["vol_ratio"] >= MIN_VOL_RATIO,                 # 9. Institutional Volume Spike
            strong_body and c["close"] > c["open"],          # 10. Strong Bullish Body
            len(candles) > 0,                                # 11. Candlestick Pattern
            len(smc_tags) > 0,                               # 12. SMC / Liquidity / Fib
        ]
    else:
        chks = [
            price < c["ch_short"],                           # 1. Chandelier Exit Bearish
            c["vi_minus"] > c["vi_plus"],                    # 2. Vortex Downtrend
            c["vi_minus"] > p["vi_minus"],                   # 3. Vortex Strengthening
            price < c["kc_mid"],                             # 4. Below Keltner Midline
            price < c["kama"] and c["kama"] < p["kama"],     # 5. Falling KAMA
            c["efi"] < 0 and c["efi"] < p["efi"],            # 6. Elder Force Selling Surge
            c["ha_c"] < c["ha_o"] and p["ha_c"] < p["ha_o"], # 7. 2x Red Heikin-Ashi
            price <= c["rng_low"] * 1.004 or "Resistance Retest" in smc_tags, # 8. Breakdown / Retest
            c["vol_ratio"] >= MIN_VOL_RATIO,                 # 9. Institutional Volume Spike
            strong_body and c["close"] < c["open"],          # 10. Strong Bearish Body
            len(candles) > 0,                                # 11. Candlestick Pattern
            len(smc_tags) > 0,                               # 12. SMC / Liquidity / Fib
        ]

    passed = sum(bool(x) for x in chks)
    pct = (passed / len(chks)) * 100
    if pct < CONFIRM_PCT:
        return None

    # Protected SL: max of 2.0x ATR OR recent Swing High/Low buffer
    sw_low = float(d15["low"].iloc[-12:-1].min())
    sw_high = float(d15["high"].iloc[-12:-1].max())
    sgn = 1 if is_long else -1
    if is_long:
        risk = max(price - (sw_low - 0.3 * atr), atr * SL_BUFFER_ATR)
    else:
        risk = max((sw_high + 0.3 * atr) - price, atr * SL_BUFFER_ATR)

    return {
        "symbol": symbol,
        "direction": "LONG" if is_long else "SHORT",
        "entry": price,
        "sl": price - sgn * risk,
        "t1": price + sgn * risk * RISK_REWARD[0],
        "t2": price + sgn * risk * RISK_REWARD[1],
        "t3": price + sgn * risk * RISK_REWARD[2],
        "pct": round(pct, 1),
        "checks": f"{passed}/{len(chks)}",
        "vol": round(float(c["vol_ratio"]), 2),
        "vortex": f"{c['vi_plus']:.2f}/{c['vi_minus']:.2f}",
        "candle": ", ".join(candles[:2]),
        "smc": " + ".join(smc_tags[:3]),
        "source": src,
        "ts": float(time.time()),
    }


def publish(state, sig, btc_txt):
    sym = sig["symbol"]
    if any(t["symbol"] == sym for t in state["open_trades"]):
        return
    if len(state["open_trades"]) >= MAX_OPEN_TRADES:
        return
    if state["daily_signals"] >= MAX_DAILY_SIGNALS:
        return
    state["daily_signals"] += 1
    state["open_trades"].append(sig)
    state["cooldowns"][sym] = time.time()

    emoji = "🟢" if sig["direction"] == "LONG" else "🔴"
    action = "BUY / LONG" if sig["direction"] == "LONG" else "SELL / SHORT"
    t1p = abs((sig["t1"] - sig["entry"]) / sig["entry"]) * 100
    t2p = abs((sig["t2"] - sig["entry"]) / sig["entry"]) * 100
    t3p = abs((sig["t3"] - sig["entry"]) / sig["entry"]) * 100
    slp = abs((sig["sl"] - sig["entry"]) / sig["entry"]) * 100

    msg = (
        f"{emoji} <b>[BOT 3: CHANDELIER + VORTEX + SMC PRO] ({state['daily_signals']}/{MAX_DAILY_SIGNALS})</b>\n\n"
        f"🪙 <b>Pair:</b> {sym} ({sig['source']})\n"
        f"📈 <b>Action:</b> {action} | <b>MTF:</b> 4/4 (4h/1h/30m/15m)\n"
        f"₿ <b>BTC 1h Filter:</b> {btc_txt}\n"
        f"⭐ <b>Score:</b> {sig['checks']} ({sig['pct']}%)\n"
        f"🌀 <b>Vortex (VI+/VI-):</b> {sig['vortex']} | <b>Vol:</b> {sig['vol']}x\n"
        f"🕯️ <b>Candle:</b> {sig['candle']}\n"
        f"🧠 <b>SMC / Retest:</b> {sig['smc']}\n\n"
        f"🎯 <b>Entry:</b> ${sig['entry']:.6g}\n"
        f"🛡️ <b>Protected SL (2.0x ATR/Swing):</b> ${sig['sl']:.6g} (-{slp:.2f}%)\n"
        f"⚡ <b>T1 (1.5R — 50% book + SL→BE):</b> ${sig['t1']:.6g} (+{t1p:.2f}%)\n"
        f"✅ <b>T2 (2.5R):</b> ${sig['t2']:.6g} (+{t2p:.2f}%)\n"
        f"🏆 <b>T3 (3.5R):</b> ${sig['t3']:.6g} (+{t3p:.2f}%)\n\n"
        f"⏰ {now().strftime('%d-%b %I:%M %p IST')}\n"
        f"💡 <i>Risk 1–2% max | Isolated 2x–3x</i>"
    )
    telegram(msg)


def run_scan(state):
    if state["daily_signals"] >= MAX_DAILY_SIGNALS:
        logging.info("Daily limit reached (%d/%d).", state["daily_signals"], MAX_DAILY_SIGNALS)
        return
    btc_trend = get_btc_1h_trend()
    btc_txt = "BULLISH 🟢" if btc_trend == 1 else ("BEARISH 🔴" if btc_trend == -1 else "NEUTRAL ⚪")
    logging.info("BTC 1h Trend: %s | Scanning Top %d Pairs...", btc_txt, len(PAIRS))

    todo = [s for s in PAIRS if time.time() - state["cooldowns"].get(s, 0) >= COOLDOWN_MINUTES * 60]
    with ThreadPoolExecutor(max_workers=4) as pool:
        cands = [r for r in pool.map(lambda s: analyze(s, btc_trend), todo) if r]

    logging.info(f"Found {len(cands)} confirmed 95%+ setups.")
    for sig in cands[:2]:
        if state["daily_signals"] >= MAX_DAILY_SIGNALS:
            break
        publish(state, sig, btc_txt)
    save_state(state)


if __name__ == "__main__":
    state = load_state()
    run_scan(state)
