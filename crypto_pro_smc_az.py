import os
import json
import time
import requests
import pandas as pd
import numpy as np
import ccxt
from datetime import datetime, timezone

# ============================================================
# [BOT 1: A-to-Z ICHIMOKU + SQUEEZE + SMC + VWAP + ADX + VOL — BUY ONLY]
# All Active Liquid CoinDCX USDT Coins | 4/4 MTF | BTC 1h Filter | 95%+
# ============================================================

TELEGRAM_BOT_TOKEN = (os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN") or "9129289068:AAGZaRSJkVKZaijXTyOZOok0OCVdZCNjzxk").strip()
TELEGRAM_CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID") or "8614440597").strip()

STATE_FILE = "crypto_az_state.json"
TIMEFRAME = "15m"
MTF_TIMEFRAMES = ["4h", "1h", "30m", "15m"]
BTC_FILTER_TF = "1h"

COOLDOWN_MINUTES = 180           # 3 ghante tak ek coin repeat nahi hoga
MAX_DAILY_SIGNALS = 6            # Din mein max 6 confirmed signals
MIN_24H_VOLUME_USDT = 1_000_000  # Fake/low-volume coins skip (safety)
MIN_CONFIDENCE_PCT = 95.0        # 95%+ strict confirmation (14/14 checks)
MIN_ADX = 20.0                   # Choppy/sideways market filter
MIN_VOL_RATIO = 1.30             # Buying volume >= 1.3x average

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

    # 1. Hull Moving Average (HMA 21)
    df["hma21"] = calc_hma(c, 21)

    # 2. Ichimoku Cloud (9, 26, 52)
    df["tenkan"] = (h.rolling(9).max() + l.rolling(9).min()) / 2
    df["kijun"] = (h.rolling(26).max() + l.rolling(26).min()) / 2
    df["senkou_a"] = ((df["tenkan"] + df["kijun"]) / 2).shift(26)
    df["senkou_b"] = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)

    # 3. ATR (14) for SL/TP & Keltner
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

    # 7. Donchian Channel (20)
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

    # 13. ADX (14) — Trend Strength Filter
    plus_dm = (h - h.shift(1)).clip(lower=0)
    minus_dm = (l.shift(1) - l).clip(lower=0)
    plus_dm = np.where(plus_dm > minus_dm, plus_dm, 0.0)
    minus_dm = np.where(minus_dm > plus_dm, minus_dm, 0.0)
    tr14 = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    pdi = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / tr14
    mdi = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / tr14
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=1/14, adjust=False).mean()

    # 14. Volume Ratio (Institutional Spike Filter)
    df["vol_ma"] = v.rolling(20).mean()
    df["vol_ratio"] = v / df["vol_ma"].replace(0, np.nan)

    return df


# ================= SMC BULLISH CHECK (BOS / FVG / OB) =================
def has_bullish_smc(df):
    if len(df) < 30:
        return False, "None"
    last = df.iloc[-2]
    prev = df.iloc[-3]
    p2 = df.iloc[-4]
    sw_high = df["high"].iloc[-22:-3].max()
    tags = []
    if last["close"] > sw_high:
        tags.append("BOS")
    if p2["high"] < last["low"]:
        tags.append("FVG")
    avg_rng = (df["high"] - df["low"]).iloc[-15:-2].mean()
    if prev["close"] < prev["open"] and last["close"] > last["open"] and (last["close"] - last["open"]) > 1.1 * avg_rng:
        tags.append("OB")
    return (len(tags) > 0), ("+".join(tags) if tags else "None")


# ================= MTF BIAS & BTC 1H FILTER =================
def get_tf_bias(df):
    c = df.iloc[-2]
    p = df.iloc[-3]
    bull = sum([
        c["tenkan"] > c["kijun"],
        c["close"] > c["hma21"],
        c["hma21"] > p["hma21"],
    ])
    bear = sum([
        c["tenkan"] < c["kijun"],
        c["close"] < c["hma21"],
        c["hma21"] < p["hma21"],
    ])
    if bull >= 2:
        return 1
    if bear >= 2:
        return -1
    return 0


def get_btc_1h_trend():
    try:
        df = fetch_ohlcv("BTC/USDT", BTC_FILTER_TF, limit=120)
        return get_tf_bias(df)
    except Exception as e:
        print(f"BTC 1h filter error: {e}")
        return 0


# ================= SCANNER (BUY ONLY) =================
def scan_symbol(symbol, state, btc_trend):
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    daily = state.setdefault("daily", {})
    if daily.get(today, 0) >= MAX_DAILY_SIGNALS:
        return

    now = time.time()
    if (now - state["last_signals"].get(symbol, 0)) < COOLDOWN_MINUTES * 60:
        return

    # STRICT BUY ONLY: Jab tak BTC 1h BULLISH nahi hai, BUY scan band rahega
    if btc_trend != 1:
        return

    # Fetch 4 Timeframes: 4h, 1h, 30m, 15m
    dfs = {}
    for tf in MTF_TIMEFRAMES:
        dfs[tf] = fetch_ohlcv(symbol, tf, limit=220 if tf == TIMEFRAME else 120)
        time.sleep(0.1)

    mtf_biases = [get_tf_bias(dfs[tf]) for tf in MTF_TIMEFRAMES]
    # Sirf 4/4 BULLISH alignment allow (NO SELL)
    if not all(b == 1 for b in mtf_biases):
        return

    df = dfs[TIMEFRAME]
    c = df.iloc[-2]
    p = df.iloc[-3]

    price = float(c["close"])
    atr = float(c["atr"])
    if np.isnan(atr) or atr <= 0:
        return

    cloud_top = max(float(c["senkou_a"]), float(c["senkou_b"]))
    recent_squeeze = bool(df["squeeze_on"].iloc[-6:-1].any())
    smc_ok, smc_tags = has_bullish_smc(df)

    # 14-Point Institutional BUY Strategy Checklist
    buy_checks = [
        price > cloud_top,                                       # 1. Ichimoku Cloud Breakout
        c["tenkan"] > c["kijun"],                                # 2. TK Bullish Cross
        c["hma21"] > p["hma21"] and price > c["hma21"],          # 3. HMA21 Rising
        c["sqz_mom"] > 0 and c["sqz_mom"] > p["sqz_mom"],        # 4. TTM Squeeze Momentum Up
        c["cmf"] > 0.05,                                         # 5. Smart Money Inflow (CMF)
        c["mfi"] > 52 and c["mfi"] < 80,                         # 6. MFI Buying Strength
        c["aroon_up"] > c["aroon_dn"] and c["aroon_up"] >= 60,   # 7. Aroon Trend Up
        c["trix"] > p["trix"],                                   # 8. TRIX Accelerating Up
        price > c["psar"],                                       # 9. Parabolic SAR Bullish
        (recent_squeeze or price >= c["don_high"] * 0.998),      # 10. Squeeze / Donchian Release
        price > c["vwap"] and (50 < c["rsi"] < 74),              # 11. Above VWAP + Strong RSI
        smc_ok,                                                  # 12. SMC (BOS / FVG / Bullish OB)
        c["adx"] >= MIN_ADX,                                     # 13. ADX Strong Trend Filter
        c["vol_ratio"] >= MIN_VOL_RATIO,                         # 14. Volume Spike Confirmation
    ]

    buy_pct = (sum(buy_checks) / len(buy_checks)) * 100
    if buy_pct < MIN_CONFIDENCE_PCT:
        return

    btc_txt = "BULLISH 🟢"
    risk = atr * 2.0
    sl = price - risk
    t1, t2, t3 = price + risk * 1.5, price + risk * 2.5, price + risk * 3.5
    sqz_lbl = "FIRE 🔥" if recent_squeeze else "BREAKOUT ⚡"
    pair_lbl = f"{symbol} (GOLD)" if symbol in ("PAXG/USDT", "XAUT/USDT") else symbol

    msg = (
        f"🟢 <b>[BOT 1: A-to-Z BUY PRO] ({buy_pct:.0f}%)</b>\n"
        f"<b>Signal:</b> BUY | <b>Pair:</b> {pair_lbl} | <b>MTF:</b> 4/4 (4h/1h/30m/15m)\n"
        f"<b>BTC 1h Filter:</b> {btc_txt} | <b>Squeeze:</b> {sqz_lbl}\n"
        f"<b>SMC:</b> {smc_tags} | <b>RSI:</b> {c['rsi']:.1f} | <b>CMF:</b> {c['cmf']:.2f}\n"
        f"<b>ADX:</b> {c['adx']:.1f} | <b>Volume:</b> {c['vol_ratio']:.2f}x Avg\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📍 <b>Entry:</b> {price:.6g}\n"
        f"🛑 <b>Stop Loss (2.0x ATR):</b> {sl:.6g}\n"
        f"🎯 <b>T1 (1.5R - Move SL to BE):</b> {t1:.6g}\n"
        f"🎯 <b>T2 (2.5R):</b> {t2:.6g}\n"
        f"🎯 <b>T3 (3.5R):</b> {t3:.6g}\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"✅ <b>Strategy:</b> Ichimoku + HMA21 + TTM Squeeze + VWAP + RSI + SMC ({smc_tags}) + ADX + Vol + CMF/MFI + Aroon + TRIX + PSAR\n"
        f"⚠️ <i>Risk 1-2% capital | 2x-3x isolated leverage max.</i>"
    )
    send_telegram(msg)
    state["last_signals"][symbol] = now
    daily[today] = daily.get(today, 0) + 1


def main():
    print(f"[{datetime.now(timezone.utc)}] Scanning A-to-Z CoinDCX Liquid Coins (Bot 1 - BUY ONLY)...")
    btc_trend = get_btc_1h_trend()
    print(f"BTC 1h Trend: {btc_trend} (1=BULL, -1=BEAR, 0=NEUTRAL)")
    if btc_trend != 1:
        print("BTC 1h is not BULLISH — pausing BUY scan.")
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
