import os
import json
import time
import requests
import pandas as pd
import numpy as np
import ccxt
from datetime import datetime, timezone

# ================= CONFIGURATION =================
TELEGRAM_BOT_TOKEN = (os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN") or "9129289068:AAGZaRSJkVKZaijXTyOZOok0OCVdZCNjzxk").strip()
TELEGRAM_CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "8614440597").strip()

STATE_FILE = "crypto_az_state.json"
TIMEFRAME = "15m"
MTF_TIMEFRAMES = ["4h", "1h", "30m", "15m"]
BTC_FILTER_TF = "1h"

COOLDOWN_MINUTES = 180           # 3 ghante tak ek coin repeat nahi hoga
MAX_DAILY_SIGNALS = 6            # Din mein max 6 confirmed signals

MAX_COINS_TO_SCAN = 50           # Top 50 CoinDCX/CoinSwitch active USDT coins
MIN_24H_VOLUME_USDT = 1_000_000  # Low-volume coins skip
MIN_SCORE_TO_ALERT = 14.25       # 15.0 mein se 14.25 (95%+ confirm)

exchange = ccxt.kucoin({"enableRateLimit": True})


# ================= FETCH TOP 50 COINDCX / COINSWITCH COINS =================
def get_coindcx_coinswitch_symbols():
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
    symbols = [s for s, _ in selected[:MAX_COINS_TO_SCAN]]

    if not symbols:
        symbols = [
            "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT",
            "ADA/USDT", "DOGE/USDT", "AVAX/USDT", "LINK/USDT", "DOT/USDT",
            "SUI/USDT", "ARB/USDT", "OP/USDT", "APT/USDT", "INJ/USDT",
            "NEAR/USDT", "UNI/USDT", "LTC/USDT", "SHIB/USDT", "AAVE/USDT"
        ]
    print(f"Total coins selected for scanning: {len(symbols)}")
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
    if not TELEGRAM_BOT_TOKEN or "YOUR_" in TELEGRAM_BOT_TOKEN:
        print(message)
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}
    try:
        r = requests.post(url, json=payload, timeout=10)
        if r.status_code != 200:
            print(f"Telegram API Error ({r.status_code}): {r.text}")
        else:
            print("Telegram alert sent!")
    except Exception as e:
        print(f"Telegram error: {e}")


# ================= DATA & ALL TOP INDICATORS =================
def fetch_ohlcv(symbol, timeframe=TIMEFRAME, limit=220):
    bars = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(bars, columns=["timestamp", "open", "high", "low", "close", "volume"])

    # 1. EMAs
    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema15"] = df["close"].ewm(span=15, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

    # 2. Volume, OBV & Buying/Selling Pressure
    df["vol_ma20"] = df["volume"].rolling(20).mean()
    df["obv"] = (np.sign(df["close"].diff()) * df["volume"]).fillna(0).cumsum()
    df["obv_ema20"] = df["obv"].ewm(span=20, adjust=False).mean()
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["buy_pressure"] = ((df["close"] - df["low"]) / rng).fillna(0.5)
    df["sell_pressure"] = ((df["high"] - df["close"]) / rng).fillna(0.5)

    # 3. VWAP
    tp = (df["high"] + df["low"] + df["close"]) / 3
    df["vwap"] = (tp * df["volume"]).rolling(96, min_periods=1).sum() / df["volume"].rolling(96, min_periods=1).sum()

    # 4. Bollinger Bands (20, 2)
    bb_mid = df["close"].rolling(20).mean()
    bb_std = df["close"].rolling(20).std()
    df["bb_upper"] = bb_mid + (2 * bb_std)
    df["bb_lower"] = bb_mid - (2 * bb_std)
    df["bb_mid"] = bb_mid

    # 5. RSI (14)
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    # 6. Stochastic RSI (14, 14, 3, 3)
    rsi_min = df["rsi"].rolling(14).min()
    rsi_max = df["rsi"].rolling(14).max()
    stoch_rsi = ((df["rsi"] - rsi_min) / (rsi_max - rsi_min).replace(0, np.nan)) * 100
    df["stoch_k"] = stoch_rsi.rolling(3).mean()
    df["stoch_d"] = df["stoch_k"].rolling(3).mean()

    # 7. MACD (12, 26, 9)
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()

    # 8. ATR (14) & ADX (14)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"] - df["close"].shift()).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()

    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_di = 100 * (pd.Series(plus_dm, index=df.index).rolling(14).mean() / df["atr"])
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).rolling(14).mean() / df["atr"])
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["adx"] = dx.rolling(14).mean()

    # 9. Supertrend (10, 3)
    hl2 = (df["high"] + df["low"]) / 2
    atr10 = tr.rolling(10).mean()
    upper = hl2 + (3.0 * atr10)
    lower = hl2 - (3.0 * atr10)
    st_dir = [1] * len(df)
    for i in range(1, len(df)):
        if df["close"].iloc[i] > upper.iloc[i - 1]:
            st_dir[i] = 1
        elif df["close"].iloc[i] < lower.iloc[i - 1]:
            st_dir[i] = -1
        else:
            st_dir[i] = st_dir[i - 1]
    df["supertrend"] = st_dir

    return df


# ================= BTC 1H TREND FILTER =================
def get_btc_1h_trend():
    try:
        df = fetch_ohlcv("BTC/USDT", BTC_FILTER_TF, limit=120)
        c = df.iloc[-2]
        bull = sum([
            c["ema9"] > c["ema15"],
            c["close"] > c["ema50"],
            c["macd"] > c["macd_signal"],
        ])
        bear = sum([
            c["ema9"] < c["ema15"],
            c["close"] < c["ema50"],
            c["macd"] < c["macd_signal"],
        ])
        if bull >= 2:
            return 1   # BULLISH
        if bear >= 2:
            return -1  # BEARISH
        return 0       # NEUTRAL
    except Exception as e:
        print(f"BTC 1h filter error: {e}")
        return 0


def get_tf_bias(df):
    c = df.iloc[-2]
    bull = sum([
        c["ema9"] > c["ema15"],
        c["close"] > c["ema50"],
        c["macd"] > c["macd_signal"],
    ])
    bear = sum([
        c["ema9"] < c["ema15"],
        c["close"] < c["ema50"],
        c["macd"] < c["macd_signal"],
    ])
    if bull >= 2:
        return 1
    if bear >= 2:
        return -1
    return 0


def get_poc_level(df, lookback=60, bins=20):
    recent = df.iloc[-lookback:]
    hist, bin_edges = np.histogram(recent["close"], bins=bins, weights=recent["volume"])
    max_idx = np.argmax(hist)
    return float((bin_edges[max_idx] + bin_edges[max_idx + 1]) / 2)


def get_support_resistance(df, lookback=40):
    recent = df.iloc[-(lookback + 2):-2]
    return float(recent["low"].min()), float(recent["high"].max())


# ================= SMC & ALL PATTERNS =================
def candle_metrics(c):
    body = abs(c["close"] - c["open"])
    rng = max(c["high"] - c["low"], 1e-9)
    upper_wick = c["high"] - max(c["open"], c["close"])
    lower_wick = min(c["open"], c["close"]) - c["low"]
    return body, rng, upper_wick, lower_wick


def detect_liquidity_sweep(df):
    recent = df.iloc[-22:-2]
    c = df.iloc[-2]
    swing_high = float(recent["high"].max())
    swing_low = float(recent["low"].min())
    if c["high"] > swing_high and c["close"] < swing_high:
        return "BEARISH_SWEEP"
    if c["low"] < swing_low and c["close"] > swing_low:
        return "BULLISH_SWEEP"
    return None


def detect_fvg(df):
    recent = df.iloc[-12:-1]
    for i in range(len(recent) - 2, 0, -1):
        c1, c3 = recent.iloc[i - 1], recent.iloc[i + 1]
        if c3["low"] > c1["high"]:
            return "BULLISH_FVG"
        if c3["high"] < c1["low"]:
            return "BEARISH_FVG"
    return None


def detect_order_block(df, side):
    recent = df.iloc[-25:-2]
    if side == "BUY":
        for i in range(len(recent) - 3, 2, -1):
            c, nxt = recent.iloc[i], recent.iloc[i + 1]
            if c["close"] < c["open"] and (nxt["close"] - nxt["open"]) > 1.3 * recent["atr"].iloc[i]:
                return float(c["low"]), float(c["high"])
    else:
        for i in range(len(recent) - 3, 2, -1):
            c, nxt = recent.iloc[i], recent.iloc[i + 1]
            if c["close"] > c["open"] and (nxt["open"] - nxt["close"]) > 1.3 * recent["atr"].iloc[i]:
                return float(c["low"]), float(c["high"])
    return None, None


def detect_mss_bos(df):
    recent = df.iloc[-25:-3]
    c = df.iloc[-2]
    if c["close"] > float(recent["high"].max()):
        return "BULLISH_BOS"
    if c["close"] < float(recent["low"].min()):
        return "BEARISH_BOS"
    return None


def detect_rsi_divergence(df):
    p_now, p_prev = df["close"].iloc[-2], df["close"].iloc[-12]
    r_now, r_prev = df["rsi"].iloc[-2], df["rsi"].iloc[-12]
    if p_now < p_prev and r_now > r_prev:
        return "BULLISH_DIV"
    if p_now > p_prev and r_now < r_prev:
        return "BEARISH_DIV"
    return None


def detect_double_top_bottom(df):
    win = df.iloc[-30:-2]
    lows = win["low"].nsmallest(2)
    highs = win["high"].nlargest(2)
    if len(lows) == 2 and abs(lows.iloc[0] - lows.iloc[1]) / max(lows.iloc[0], 1e-9) <= 0.008:
        if df["close"].iloc[-2] > df["open"].iloc[-2]:
            return "DOUBLE_BOTTOM"
    if len(highs) == 2 and abs(highs.iloc[0] - highs.iloc[1]) / max(highs.iloc[0], 1e-9) <= 0.008:
        if df["close"].iloc[-2] < df["open"].iloc[-2]:
            return "DOUBLE_TOP"
    return None


def detect_breakout_retest(df):
    prev_res = float(df["high"].iloc[-30:-6].max())
    prev_sup = float(df["low"].iloc[-30:-6].min())
    c = df.iloc[-2]
    if c["low"] <= prev_res * 1.004 and c["close"] > prev_res:
        return "BULL_RETEST"
    if c["high"] >= prev_sup * 0.996 and c["close"] < prev_sup:
        return "BEAR_RETEST"
    return None


def detect_patterns(df):
    c1, c2, c3 = df.iloc[-4], df.iloc[-3], df.iloc[-2]
    b1, r1, _, _ = candle_metrics(c1)
    b2, r2, uw2, lw2 = candle_metrics(c2)
    b3, r3, _, lw3 = candle_metrics(c3)

    bull_confirm = c3["close"] > c3["open"] and c3["close"] > c2["high"]
    bear_confirm = c3["close"] < c3["open"] and c3["close"] < c2["low"]

    # Bullish Candlestick Patterns
    if lw2 >= 2 * b2 and uw2 <= 0.35 * r2 and bull_confirm:
        return "BUY", "Hammer/PinBar", min(c2["low"], c3["low"])
    if c1["close"] < c1["open"] and c2["close"] > c2["open"] and c2["open"] <= c1["close"] and c2["close"] >= c1["open"] and c3["close"] > c2["open"]:
        return "BUY", "BullEngulf", min(c1["low"], c2["low"])
    if c1["close"] < c1["open"] and b1 > 0.5 * r1 and b2 < 0.35 * r2 and c3["close"] > c3["open"] and c3["close"] > (c1["open"] + c1["close"]) / 2:
        return "BUY", "MorningStar", min(c1["low"], c2["low"], c3["low"])
    if c1["close"] > c1["open"] and c2["close"] > c2["open"] and c3["close"] > c3["open"] and c3["close"] > c2["close"] > c1["close"]:
        return "BUY", "3WhiteSoldiers", min(c1["low"], c2["low"])
    if c1["close"] < c1["open"] and c2["close"] < c2["open"] and b2 < b1 and lw3 >= 1.5 * b3 and bull_confirm:
        return "BUY", "ExhaustionPin", min(c2["low"], c3["low"])

    # Bearish Candlestick Patterns
    if uw2 >= 2 * b2 and lw2 <= 0.35 * r2 and bear_confirm:
        return "SELL", "ShootingStar", max(c2["high"], c3["high"])
    if c1["close"] > c1["open"] and c2["close"] < c2["open"] and c2["open"] >= c1["close"] and c2["close"] <= c1["open"] and bear_confirm:
        return "SELL", "BearEngulf", max(c1["high"], c2["high"])
    if c1["close"] > c1["open"] and b1 > 0.5 * r1 and b2 < 0.35 * r2 and c3["close"] < c3["open"] and c3["close"] < (c1["open"] + c1["close"]) / 2:
        return "SELL", "EveningStar", max(c1["high"], c2["high"], c3["high"])
    if c1["close"] < c1["open"] and c2["close"] < c2["open"] and c3["close"] < c3["open"] and c3["close"] < c2["close"] < c1["close"]:
        return "SELL", "3BlackCrows", max(c1["high"], c2["high"])

    return None, None, None


# ================= SCANNER =================
def scan_symbol(symbol, state, btc_trend):
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    daily = state.setdefault("daily", {})
    if daily.get(today, 0) >= MAX_DAILY_SIGNALS:
        return

    now = time.time()
    if (now - state["last_signals"].get(symbol, 0)) < COOLDOWN_MINUTES * 60:
        return

    # Fetch 4 Timeframes: 4h, 1h, 30m, 15m
    dfs = {tf: fetch_ohlcv(symbol, tf, limit=120 if tf != TIMEFRAME else 220) for tf in MTF_TIMEFRAMES}
    mtf_biases = [get_tf_bias(dfs[tf]) for tf in MTF_TIMEFRAMES]
    bull_mtf = sum(1 for b in mtf_biases if b == 1)
    bear_mtf = sum(1 for b in mtf_biases if b == -1)

    # Compulsory 4/4 MTF Alignment
    if bull_mtf == 4:
        mtf_side = "BUY"
    elif bear_mtf == 4:
        mtf_side = "SELL"
    else:
        return

    # BTC 1h Trend Filter (skip for BTC and Gold)
    if symbol not in ("BTC/USDT", "PAXG/USDT", "XAUT/USDT"):
        if mtf_side == "BUY" and btc_trend == -1:
            return
        if mtf_side == "SELL" and btc_trend == 1:
            return

    df = dfs[TIMEFRAME]
    htf = dfs["1h"]
    c = df.iloc[-2]

    price = float(c["close"])
    atr = float(c["atr"])
    if np.isnan(atr) or atr == 0:
        return

    rsi = float(c["rsi"]) if not np.isnan(c["rsi"]) else 50.0
    adx = float(c["adx"]) if not np.isnan(c["adx"]) else 15.0
    poc = get_poc_level(df)
    support, resistance = get_support_resistance(df)

    sweep = detect_liquidity_sweep(df)
    fvg = detect_fvg(df)
    bos = detect_mss_bos(df)
    rsi_div = detect_rsi_divergence(df)
    dbl_pat = detect_double_top_bottom(df)
    retest = detect_breakout_retest(df)
    pat_side, pattern, _ = detect_patterns(df)

    # Flags
    ema_bull = c["ema9"] > c["ema15"] and price > c["ema50"]
    ema_bear = c["ema9"] < c["ema15"] and price < c["ema50"]
    htf_bull = htf.iloc[-2]["close"] > htf.iloc[-2]["ema50"]
    htf_bear = htf.iloc[-2]["close"] < htf.iloc[-2]["ema50"]
    above_vwap = price > c["vwap"]
    below_vwap = price < c["vwap"]
    macd_bull = c["macd"] > c["macd_signal"]
    macd_bear = c["macd"] < c["macd_signal"]
    st_bull = int(c["supertrend"]) == 1
    st_bear = int(c["supertrend"]) == -1
    obv_bull = c["obv"] > c["obv_ema20"]
    obv_bear = c["obv"] < c["obv_ema20"]
    stoch_bull = (c["stoch_k"] > c["stoch_d"]) and (c["stoch_k"] < 80)
    stoch_bear = (c["stoch_k"] < c["stoch_d"]) and (c["stoch_k"] > 20)
    bb_bull = c["low"] <= c["bb_lower"] * 1.005 or price > c["bb_mid"]
    bb_bear = c["high"] >= c["bb_upper"] * 0.995 or price < c["bb_mid"]
    high_vol = c["volume"] > c["vol_ma20"]

    near_support = abs(price - support) / price <= 0.015
    near_resistance = abs(price - resistance) / price <= 0.015

    # Confluence Scoring (Max 15.0)
    buy_score, sell_score = 0.0, 0.0
    buy_r, sell_r = [], []

    # BUY Confluence
    if sweep == "BULLISH_SWEEP": buy_score += 2.0; buy_r.append("SSL Sweep")
    if bos == "BULLISH_BOS": buy_score += 1.5; buy_r.append("BOS")
    if fvg == "BULLISH_FVG": buy_score += 1.0; buy_r.append("FVG")
    if pat_side == "BUY": buy_score += 1.5; buy_r.append(pattern)
    if dbl_pat == "DOUBLE_BOTTOM": buy_score += 1.0; buy_r.append("W-Bottom")
    if retest == "BULL_RETEST": buy_score += 1.0; buy_r.append("Retest")
    if rsi_div == "BULLISH_DIV": buy_score += 1.0; buy_r.append("RSI-Div")
    if near_support: buy_score += 0.8; buy_r.append("Support")
    if ema_bull and htf_bull: buy_score += 1.2; buy_r.append("EMA+4/4MTF")
    if above_vwap: buy_score += 0.6; buy_r.append("VWAP")
    if macd_bull: buy_score += 0.7; buy_r.append("MACD")
    if st_bull: buy_score += 0.7; buy_r.append("ST")
    if stoch_bull: buy_score += 0.5; buy_r.append("StochRSI")
    if obv_bull: buy_score += 0.5; buy_r.append("OBV")
    if bb_bull: buy_score += 0.4; buy_r.append("BB")
    if high_vol and c["buy_pressure"] >= 0.55: buy_score += 0.6; buy_r.append("BuyVol")

    # SELL Confluence
    if sweep == "BEARISH_SWEEP": sell_score += 2.0; sell_r.append("BSL Sweep")
    if bos == "BEARISH_BOS": sell_score += 1.5; sell_r.append("BOS")
    if fvg == "BEARISH_FVG": sell_score += 1.0; sell_r.append("FVG")
    if pat_side == "SELL": sell_score += 1.5; sell_r.append(pattern)
    if dbl_pat == "DOUBLE_TOP": sell_score += 1.0; sell_r.append("M-Top")
    if retest == "BEAR_RETEST": sell_score += 1.0; sell_r.append("Retest")
    if rsi_div == "BEARISH_DIV": sell_score += 1.0; sell_r.append("RSI-Div")
    if near_resistance: sell_score += 0.8; sell_r.append("Resistance")
    if ema_bear and htf_bear: sell_score += 1.2; sell_r.append("EMA+4/4MTF")
    if below_vwap: sell_score += 0.6; sell_r.append("VWAP")
    if macd_bear: sell_score += 0.7; sell_r.append("MACD")
    if st_bear: sell_score += 0.7; sell_r.append("ST")
    if stoch_bear: sell_score += 0.5; sell_r.append("StochRSI")
    if obv_bear: sell_score += 0.5; sell_r.append("OBV")
    if bb_bear: sell_score += 0.4; sell_r.append("BB")
    if high_vol and c["sell_pressure"] >= 0.55: sell_score += 0.6; sell_r.append("SellVol")

    btc_txt = "BULLISH 🟢" if btc_trend == 1 else ("BEARISH 🔴" if btc_trend == -1 else "NEUTRAL ⚪")

    if mtf_side == "BUY" and buy_score >= MIN_SCORE_TO_ALERT and buy_score > sell_score:
        side, score, reasons = "BUY", min(buy_score, 15.0), " + ".join(buy_r)
        ob_low, ob_high = detect_order_block(df, "BUY")
        ob_txt = f"{ob_low:.6g}-{ob_high:.6g}" if ob_low else f"~{support:.6g}"
        risk = atr * 2.0
        sl = price - risk
        rev_zone = max(resistance, price + 2.5 * atr)
        t1, t2, t3 = price + risk * 1.5, price + risk * 2.5, price + risk * 3.5
        emoji = "🟢"
    elif mtf_side == "SELL" and sell_score >= MIN_SCORE_TO_ALERT and sell_score > buy_score:
        side, score, reasons = "SELL", min(sell_score, 15.0), " + ".join(sell_r)
        ob_low, ob_high = detect_order_block(df, "SELL")
        ob_txt = f"{ob_low:.6g}-{ob_high:.6g}" if ob_low else f"~{resistance:.6g}"
        risk = atr * 2.0
        sl = price + risk
        rev_zone = min(support, price - 2.5 * atr)
        t1, t2, t3 = price - risk * 1.5, price - risk * 2.5, price - risk * 3.5
        emoji = "🔴"
    else:
        return

    conf_pct = round((score / 15.0) * 100, 1)
    msg = (
        f"{emoji} <b>[BOT 1: PRO SMC A-Z] ({score:.1f}/15 | {conf_pct}%)</b>\n"
        f"<b>Signal:</b> {side} | <b>Pair:</b> {symbol} | <b>MTF:</b> 4/4 (4h/1h/30m/15m)\n"
        f"<b>BTC 1h Filter:</b> {btc_txt}\n"
        f"<b>RSI:</b> {rsi:.1f} | <b>ADX:</b> {adx:.1f} | <b>POC:</b> {poc:.6g}\n"
        f"<b>OB / Zone:</b> {ob_txt} | <b>Rev Zone:</b> ~{rev_zone:.6g}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📍 <b>Entry:</b> {price:.6g}\n"
        f"🛑 <b>Stop Loss (2.0x ATR):</b> {sl:.6g}\n"
        f"🎯 <b>T1 (1.5R - Move SL to BE):</b> {t1:.6g}\n"
        f"🎯 <b>T2 (2.5R):</b> {t2:.6g}\n"
        f"🎯 <b>T3 (3.5R):</b> {t3:.6g}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"✅ <b>Confluence:</b> {reasons}\n"
        f"⚠️ <i>Risk 1-2% capital | 2x-3x isolated leverage max.</i>"
    )
    send_telegram(msg)
    state["last_signals"][symbol] = now
    daily[today] = daily.get(today, 0) + 1


def main():
    print(f"[{datetime.now(timezone.utc)}] Scanning Top {MAX_COINS_TO_SCAN} CoinDCX/CoinSwitch USDT coins (Bot 1 - 4/4 MTF)...")
    btc_trend = get_btc_1h_trend()
    print(f"BTC 1h Trend: {btc_trend} (1=BULL, -1=BEAR, 0=NEUTRAL)")
    symbols = get_coindcx_coinswitch_symbols()
    state = load_state()
    for sym in symbols:
        try:
            scan_symbol(sym, state, btc_trend)
        except Exception as e:
            print(f"Error scanning {sym}: {e}")
    save_state(state)


if __name__ == "__main__":
    main()
