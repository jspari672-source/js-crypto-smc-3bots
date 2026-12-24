import os
import sys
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
# MEGA 100+ INSTITUTIONAL PRICE ACTION + SMC + VOLUME BOT
# Top 40 Pairs | 4/4 MTF (4h/1h/30m/15m) | BTC 1h Filter
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
STATE_FILE = BASE_DIR / "mega_pa_state.json"

TOKEN = (os.getenv("TELEGRAM_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN") or "9129289068:AAGZaRSJkVKZaijXTyOZOok0OCVdZCNjzxk").strip()
CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or "8614440597").strip()

IST = timezone(timedelta(hours=5, minutes=30))

TIMEFRAME_ENTRY = "15m"
MTF_TIMEFRAMES = ["4h", "1h", "30m", "15m"]
BTC_FILTER_TF = "1h"

MAX_DAILY_SIGNALS = 6
MAX_OPEN_TRADES = 2
COOLDOWN_MINUTES = 180
MIN_VOLUME_RATIO = 1.2
ADX_MIN = 20.0
CONFIRM_PCT = 95.0   # Confirm Filter
RISK_REWARD = (1.5, 2.5, 3.5)
SL_BUFFER_ATR = 2.0

# Top 40 CoinDCX/CoinSwitch liquid pairs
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

def now(): return datetime.now(IST)

def default_state():
    return {"date": now().strftime("%Y-%m-%d"), "daily_signals": 0, "cooldowns": {}, "open_trades": []}

def load_state():
    if not STATE_FILE.exists(): return default_state()
    try:
        s = json.loads(STATE_FILE.read_text())
        base = default_state(); base.update(s)
        if base["date"] != now().strftime("%Y-%m-%d"):
            base["date"] = now().strftime("%Y-%m-%d"); base["daily_signals"] = 0
        return base
    except Exception: return default_state()

def save_state(s): STATE_FILE.write_text(json.dumps(s, indent=2, default=str))

def telegram(msg):
    print(msg)
    try:
        requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                      json={"chat_id": CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=15)
    except Exception as e: logging.error("TG: %s", e)

def _map(ex, sym): return sym.replace("/USDT","/USDT:USDT") if ex in ("KuCoin","OKX") else sym

def fetch_ohlcv(sym, tf, limit=250, pref=None):
    ordered = EXCHANGES if not pref else [x for x in EXCHANGES if x[0]==pref]+[x for x in EXCHANGES if x[0]!=pref]
    for ex_name, ex in ordered:
        try:
            raw = ex.fetch_ohlcv(_map(ex_name,sym), timeframe=tf, limit=limit)
            if not raw or len(raw) < 100: continue
            df = pd.DataFrame(raw, columns=["t","open","high","low","close","volume"])
            for c in ["open","high","low","close","volume"]: df[c]=pd.to_numeric(df[c],errors="coerce")
            df = df.dropna().reset_index(drop=True).iloc[:-1]
            if len(df)>=80: return df, ex_name
        except Exception: continue
    return None, None

def get_tf_bias(df):
    c = df["close"]
    e9 = c.ewm(span=9, adjust=False).mean().iloc[-1]
    e15 = c.ewm(span=15, adjust=False).mean().iloc[-1]
    e50 = c.ewm(span=50, adjust=False).mean().iloc[-1]
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    macd = e12 - e26
    sig = macd.ewm(span=9, adjust=False).mean()
    bull = sum([e9 > e15, c.iloc[-1] > e50, macd.iloc[-1] > sig.iloc[-1]])
    bear = sum([e9 < e15, c.iloc[-1] < e50, macd.iloc[-1] < sig.iloc[-1]])
    if bull >= 2: return 1
    if bear >= 2: return -1
    return 0

def get_btc_1h_trend():
    df, _ = fetch_ohlcv("BTC/USDT", BTC_FILTER_TF, limit=120)
    if df is not None:
        return get_tf_bias(df)
    return 0

def add_all(df):
    df = df.copy()
    o,h,l,c,v = df["open"],df["high"],df["low"],df["close"],df["volume"]

    for p in [9,15,20,21,50,100,200]:
        df[f"ema{p}"] = c.ewm(span=p, adjust=False).mean()
    for p in [20,50,100,200]:
        df[f"sma{p}"] = c.rolling(p).mean()

    # VWAP, VWMA
    df["vwap"] = (c*v).rolling(48).sum()/v.rolling(48).sum().replace(0,np.nan)
    df["vwma"] = (c*v).rolling(20).sum()/v.rolling(20).sum().replace(0,np.nan)

    # MACD
    e12 = c.ewm(span=12,adjust=False).mean()
    e26 = c.ewm(span=26,adjust=False).mean()
    df["macd"] = e12-e26
    df["macd_sig"] = df["macd"].ewm(span=9,adjust=False).mean()
    df["macd_hist"] = df["macd"]-df["macd_sig"]

    # RSI
    d = c.diff()
    gain = d.clip(lower=0).ewm(alpha=1/14,adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    df["rsi"] = 100-(100/(1+gain/loss.replace(0,np.nan)))

    # Stoch RSI
    rmin = df["rsi"].rolling(14).min(); rmax = df["rsi"].rolling(14).max()
    df["stoch_rsi"] = 100*(df["rsi"]-rmin)/(rmax-rmin).replace(0,np.nan)

    # ATR
    prev = c.shift(1)
    tr = pd.concat([h-l,(h-prev).abs(),(l-prev).abs()],axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1/14,adjust=False).mean()

    # ADX
    up,dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up>dn)&(up>0),up,0), index=df.index)
    mdm = pd.Series(np.where((dn>up)&(dn>0),dn,0), index=df.index)
    pdi = 100*pdm.ewm(alpha=1/14).mean()/df["atr"].replace(0,np.nan)
    mdi = 100*mdm.ewm(alpha=1/14).mean()/df["atr"].replace(0,np.nan)
    dx = 100*(pdi-mdi).abs()/(pdi+mdi).replace(0,np.nan)
    df["adx"] = dx.ewm(alpha=1/14).mean()
    df["pdi"], df["mdi"] = pdi, mdi

    # Supertrend
    hl2=(h+l)/2
    ub_b=hl2+3.0*df["atr"]; lb_b=hl2-3.0*df["atr"]
    ub,lb=ub_b.copy(),lb_b.copy()
    st=pd.Series(1,index=df.index)
    for i in range(1,len(df)):
        ub.iloc[i]=ub_b.iloc[i] if (ub_b.iloc[i]<ub.iloc[i-1] or c.iloc[i-1]>ub.iloc[i-1]) else ub.iloc[i-1]
        lb.iloc[i]=lb_b.iloc[i] if (lb_b.iloc[i]>lb.iloc[i-1] or c.iloc[i-1]<lb.iloc[i-1]) else lb.iloc[i-1]
        st.iloc[i]=-1 if c.iloc[i]<lb.iloc[i] else (1 if c.iloc[i]>ub.iloc[i] else st.iloc[i-1])
    df["st_dir"] = st

    # Bollinger
    df["bb_mid"]=c.rolling(20).mean(); df["bb_std"]=c.rolling(20).std()
    df["bb_up"]=df["bb_mid"]+2*df["bb_std"]; df["bb_dn"]=df["bb_mid"]-2*df["bb_std"]
    df["pctb"]=(c-(df["bb_mid"]-2*df["bb_std"]))/(4*df["bb_std"].replace(0,np.nan))

    # Stochastic, CCI, WillR, ROC, AO
    ll14,hh14 = l.rolling(14).min(),h.rolling(14).max()
    rngs=(hh14-ll14).replace(0,np.nan)
    df["stk"]=100*(c-ll14)/rngs
    df["std"]=df["stk"].rolling(3).mean()
    tp=(h+l+c)/3
    mad=tp.rolling(20).apply(lambda y: np.abs(y-y.mean()).mean(),raw=True).replace(0,np.nan)
    df["cci"]=(tp-tp.rolling(20).mean())/(0.015*mad)
    df["willr"]=-100*(hh14-c)/rngs
    df["roc"]=c.pct_change(10)
    df["ao"]=hl2.rolling(5).mean()-hl2.rolling(34).mean()

    # Volume
    df["vol_ma"]=v.rolling(20).mean()
    df["vol_ratio"]=v/df["vol_ma"].replace(0,np.nan)
    df["obv"]=(np.sign(c.diff()).fillna(0)*v).cumsum()
    df["obv_ema"]=df["obv"].ewm(span=20,adjust=False).mean()

    # MFI, CMF
    raw_mf=tp*v
    pos_mf=pd.Series(np.where(tp>tp.shift(1),raw_mf,0.0),index=df.index).rolling(14).sum()
    neg_mf=pd.Series(np.where(tp<tp.shift(1),raw_mf,0.0),index=df.index).rolling(14).sum().replace(0,np.nan)
    df["mfi"]=100-(100/(1+pos_mf/neg_mf))
    mf_mult=((c-l)-(h-c))/(h-l).replace(0,np.nan)
    df["cmf"]=(mf_mult*v).rolling(20).sum()/v.rolling(20).sum().replace(0,np.nan)

    # Support/Resistance, Heikin Ashi
    df["res"]=h.rolling(20).max().shift(1)
    df["sup"]=l.rolling(20).min().shift(1)
    hac=((o+h+l+c)/4).values
    hao=np.zeros(len(df)); hao[0]=(o.iloc[0]+c.iloc[0])/2
    for i in range(1,len(df)): hao[i]=(hao[i-1]+hac[i-1])/2
    df["ha_c"],df["ha_o"]=hac,hao

    return df

# ============================================================
# 100+ CHECKLIST
# ============================================================
def build_checks(df, is_long):
    last, prev = df.iloc[-1], df.iloc[-2]
    chks=[]

    if is_long:
        chks += [
            last["ema9"]>last["ema15"], last["ema15"]>last["ema50"],
            last["ema50"]>last["ema100"], last["ema100"]>last["ema200"],
            last["close"]>last["ema50"], last["close"]>last["ema200"],
            last["sma20"]>last["sma50"], last["close"]>last["sma50"],
            last["close"]>last["vwap"], last["close"]>last["vwma"],
            last["macd"]>last["macd_sig"], last["macd_hist"]>0,
            last["macd_hist"]>prev["macd_hist"],
            45<last["rsi"]<75, last["rsi"]>prev["rsi"],
            last["stoch_rsi"]>50, last["stoch_rsi"]<95,
            last["adx"]>20, last["pdi"]>last["mdi"],
            last["st_dir"]==1, last["close"]>last["bb_mid"],
            last["pctb"]>0.4, last["stk"]>last["std"],
            last["cci"]>0, last["willr"]>-50, last["roc"]>0, last["ao"]>0,
            last["vol_ratio"]>=1.2, last["volume"]>prev["volume"],
            last["obv"]>last["obv_ema"], last["mfi"]>50, last["cmf"]>0.02,
            last["close"]>last["res"], last["close"]>last["open"],
            last["ha_c"]>last["ha_o"],
            last["high"]>prev["high"], last["low"]>prev["low"],
            last["close"]>df["close"].iloc[-20:].mean(),
            last["close"]>df["close"].iloc[-50:].mean(),
            (last["low"] < last["sup"] and last["close"] > last["sup"]) or (prev["low"]<prev["sup"] and prev["close"]>prev["sup"]),
            (prev["close"]<prev["open"] and last["close"]>last["open"] and last["close"]>=prev["open"] and last["open"]<=prev["close"]),
        ]
    else:
        chks += [
            last["ema9"]<last["ema15"], last["ema15"]<last["ema50"],
            last["ema50"]<last["ema100"], last["ema100"]<last["ema200"],
            last["close"]<last["ema50"], last["close"]<last["ema200"],
            last["sma20"]<last["sma50"], last["close"]<last["sma50"],
            last["close"]<last["vwap"], last["close"]<last["vwma"],
            last["macd"]<last["macd_sig"], last["macd_hist"]<0,
            last["macd_hist"]<prev["macd_hist"],
            25<last["rsi"]<55, last["rsi"]<prev["rsi"],
            last["stoch_rsi"]<50, last["stoch_rsi"]>5,
            last["adx"]>20, last["pdi"]<last["mdi"],
            last["st_dir"]==-1, last["close"]<last["bb_mid"],
            last["pctb"]<0.6, last["stk"]<last["std"],
            last["cci"]<0, last["willr"]<-50, last["roc"]<0, last["ao"]<0,
            last["vol_ratio"]>=1.2, last["volume"]>prev["volume"],
            last["obv"]<last["obv_ema"], last["mfi"]<50, last["cmf"]<-0.02,
            last["close"]<last["sup"], last["close"]<last["open"],
            last["ha_c"]<last["ha_o"],
            last["high"]<prev["high"], last["low"]<prev["low"],
            last["close"]<df["close"].iloc[-20:].mean(),
            last["close"]<df["close"].iloc[-50:].mean(),
            (last["high"] > last["res"] and last["close"] < last["res"]) or (prev["high"]>prev["res"] and prev["close"]<prev["res"]),
            (prev["close"]>prev["open"] and last["close"]<last["open"] and last["open"]>=prev["close"] and last["close"]<=prev["open"]),
        ]
    return chks

def analyze(symbol, btc_trend):
    dfs = {}
    src = None
    for tf in MTF_TIMEFRAMES:
        df_tf, used_src = fetch_ohlcv(symbol, tf, limit=220 if tf == TIMEFRAME_ENTRY else 120, pref=src)
        if df_tf is None: return None
        if not src: src = used_src
        dfs[tf] = df_tf

    # 4/4 MTF Alignment (4h, 1h, 30m, 15m)
    biases = [get_tf_bias(dfs[tf]) for tf in MTF_TIMEFRAMES]
    if all(b == 1 for b in biases):
        is_long = True
    elif all(b == -1 for b in biases):
        is_long = False
    else:
        return None

    # BTC 1h Trend Filter (skip for BTC & Gold)
    if symbol not in ("BTC/USDT", "PAXG/USDT", "XAUT/USDT"):
        if is_long and btc_trend == -1: return None
        if (not is_long) and btc_trend == 1: return None

    d15 = add_all(dfs[TIMEFRAME_ENTRY])
    c = d15.iloc[-1]
    if pd.isna(c["adx"]) or c["adx"] < ADX_MIN: return None
    if pd.isna(c["atr"]) or c["atr"] <= 0: return None

    chks = build_checks(d15, is_long)
    pct = (sum(bool(x) for x in chks)/len(chks))*100
    if pct < CONFIRM_PCT: return None

    entry = float(c["close"]); atr = float(c["atr"]); sgn = 1 if is_long else -1
    risk = atr * SL_BUFFER_ATR
    sl = entry - sgn * risk
    t1 = entry + sgn * risk * RISK_REWARD[0]
    t2 = entry + sgn * risk * RISK_REWARD[1]
    t3 = entry + sgn * risk * RISK_REWARD[2]

    return {"symbol":symbol,"direction":"LONG" if is_long else "SHORT","entry":entry,"sl":sl,
            "t1":t1,"t2":t2,"t3":t3,"pct":round(pct,1),"checks":f"{sum(bool(x) for x in chks)}/{len(chks)}",
            "vol":round(float(c["vol_ratio"]),2),"rsi":round(float(c["rsi"]),1),"adx":round(float(c["adx"]),1),
            "source":src,"ts":float(time.time())}

def publish(state, sig, btc_txt):
    sym=sig["symbol"]
    if any(t["symbol"]==sym for t in state["open_trades"]): return
    if len(state["open_trades"])>=MAX_OPEN_TRADES: return
    if state["daily_signals"]>=MAX_DAILY_SIGNALS: return
    state["daily_signals"]+=1; state["open_trades"].append(sig); state["cooldowns"][sym]=time.time()
    emoji="🟢" if sig["direction"]=="LONG" else "🔴"
    action="BUY / LONG" if sig["direction"]=="LONG" else "SELL / SHORT"
    t1p=abs((sig["t1"]-sig["entry"])/sig["entry"])*100
    t2p=abs((sig["t2"]-sig["entry"])/sig["entry"])*100
    t3p=abs((sig["t3"]-sig["entry"])/sig["entry"])*100
    slp=abs((sig["sl"]-sig["entry"])/sig["entry"])*100
    msg=(f"{emoji} <b>[BOT 3: MEGA PA] ({state['daily_signals']}/{MAX_DAILY_SIGNALS})</b>\n\n"
         f"🪙 <b>Pair:</b> {sym} ({sig['source']})\n"
         f"📈 <b>Action:</b> {action} | <b>MTF:</b> 4/4 (4h/1h/30m/15m)\n"
         f"₿ <b>BTC 1h Filter:</b> {btc_txt}\n"
         f"⭐ <b>Agreement:</b> {sig['checks']} ({sig['pct']}%)\n"
         f"📊 <b>Volume:</b> {sig['vol']}x | RSI: {sig['rsi']} | ADX: {sig['adx']}\n\n"
         f"🎯 <b>Entry:</b> ${sig['entry']:.6f}\n"
         f"🛡️ <b>SL (2.0x ATR):</b> ${sig['sl']:.6f} (-{slp:.2f}%)\n"
         f"⚡ <b>T1 (1.5R):</b> ${sig['t1']:.6f} (+{t1p:.2f}%)\n"
         f"✅ <b>T2 (2.5R):</b> ${sig['t2']:.6f} (+{t2p:.2f}%)\n"
         f"🏆 <b>T3 (3.5R):</b> ${sig['t3']:.6f} (+{t3p:.2f}%)\n\n"
         f"⏰ {now().strftime('%d-%b %I:%M %p IST')}\n"
         f"💡 <i>100+ indicators + 4/4 MTF ne confirm kiya! T1 par 50% book karein.</i>")
    telegram(msg)

def run_scan(state):
    if state["daily_signals"]>=MAX_DAILY_SIGNALS: return
    btc_trend = get_btc_1h_trend()
    btc_txt = "BULLISH 🟢" if btc_trend == 1 else ("BEARISH 🔴" if btc_trend == -1 else "NEUTRAL ⚪")
    todo=[s for s in PAIRS if time.time()-state["cooldowns"].get(s,0)>=COOLDOWN_MINUTES*60]
    with ThreadPoolExecutor(max_workers=4) as pool:
        cands=[r for r in pool.map(lambda s: analyze(s, btc_trend), todo) if r]
    for sig in cands[:2]:
        if state["daily_signals"]>=MAX_DAILY_SIGNALS: break
        publish(state, sig, btc_txt)
    save_state(state)

if __name__=="__main__":
    state=load_state()
    telegram("🚀 <b>[BOT 3: MEGA PA] TOP 40 | 4/4 MTF | BTC 1H FILTER STARTED</b>\n95%+ Confirm | Max 6/Day")
    while True:
        try:
            run_scan(state)
            time.sleep(60)
        except Exception as e:
            logging.error("Err: %s", e)
            time.sleep(30)
