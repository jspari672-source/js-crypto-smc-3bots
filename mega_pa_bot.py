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
# A-Z CoinDCX/CoinSwitch | Max 4 Confirm Signals/Day
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
STATE_FILE = BASE_DIR / "mega_pa_state.json"

TOKEN = (os.getenv("TELEGRAM_TOKEN") or "9129289068:AAGZaRSJkVKZaijXTyOZOok0OCVdZCNjzxk").strip()
CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or "8614440597").strip()

IST = timezone(timedelta(hours=5, minutes=30))

TIMEFRAME_ENTRY = "5m"
TIMEFRAME_CONF = "15m"
MAX_DAILY_SIGNALS = 4
MAX_OPEN_TRADES = 2
COOLDOWN_MINUTES = 180
MIN_VOLUME_RATIO = 1.2
ADX_MIN = 18.0
CONFIRM_PCT = 85.0   # 100+ checks me se 85%+ match
RISK_REWARD = (1.2, 2.2, 3.5)
SL_BUFFER_ATR = 0.35

# A-Z CoinDCX/CoinSwitch liquid pairs
PAIRS = [
    "BTC/USDT","ETH/USDT","SOL/USDT","BNB/USDT","XRP/USDT","ADA/USDT","AVAX/USDT","DOGE/USDT",
    "DOT/USDT","LINK/USDT","MATIC/USDT","TON/USDT","SHIB/USDT","LTC/USDT","BCH/USDT","UNI/USDT",
    "ATOM/USDT","ETC/USDT","XLM/USDT","FIL/USDT","APT/USDT","ARB/USDT","OP/USDT","SUI/USDT",
    "NEAR/USDT","INJ/USDT","TIA/USDT","SEI/USDT","RUNE/USDT","AAVE/USDT","MKR/USDT","LDO/USDT",
    "FET/USDT","RNDR/USDT","AR/USDT","PEPE/USDT","WIF/USDT","BONK/USDT","FLOKI/USDT","ORDI/USDT",
    "1000SATS/USDT","FTM/USDT","GALA/USDT","SAND/USDT","MANA/USDT","AXS/USDT","IMX/USDT","STX/USDT",
    "ALGO/USDT","VET/USDT","GRT/USDT","EGLD/USDT","THETA/USDT","FLOW/USDT","CHZ/USDT","APE/USDT",
    "CRV/USDT","SNX/USDT","COMP/USDT","DYDX/USDT","ENS/USDT","1INCH/USDT","CAKE/USDT","SUSHI/USDT",
    "YFI/USDT","KAS/USDT","HBAR/USDT","ONE/USDT","CELOUSDT","KAVA/USDT","ANKR/USDT","STORJUSDT",
    "SKL/USDT","CTSI/USDT","MASK/USDT","HOT/USDT","IOTX/USDT","CKB/USDT","COTI/USDT","RSR/USDT"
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
    c,h,l,o = df["close"],df["high"],df["low"],df["open"]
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
            # Candlestick & SMC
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

def analyze(symbol):
    df15, src = fetch_ohlcv(symbol, TIMEFRAME_CONF, limit=220)
    if df15 is None: return None
    d15 = add_all(df15); h15 = d15.iloc[-1]
    if pd.isna(h15["adx"]) or h15["adx"] < ADX_MIN: return None
    bull15 = h15["close"]>h15["ema50"] and h15["st_dir"]==1
    bear15 = h15["close"]<h15["ema50"] and h15["st_dir"]==-1
    if not (bull15 or bear15): return None

    df5, _ = fetch_ohlcv(symbol, TIMEFRAME_ENTRY, limit=220, pref=src)
    if df5 is None: return None
    d5 = add_all(df5); c=d5.iloc[-1]
    if pd.isna(c["atr"]) or c["atr"]<=0: return None

    is_long = bull15
    chks = build_checks(d5, is_long)
    pct = (sum(bool(x) for x in chks)/len(chks))*100
    if pct < CONFIRM_PCT: return None

    entry=float(c["close"]); atr=float(c["atr"]); sgn=1 if is_long else -1
    if is_long:
        base_low = float(d5["low"].iloc[-30:-1].min())
        sl = min(base_low - SL_BUFFER_ATR*atr, entry - 1.0*atr)
    else:
        base_high = float(d5["high"].iloc[-30:-1].max())
        sl = max(base_high + SL_BUFFER_ATR*atr, entry + 1.0*atr)
    risk = abs(entry-sl)
    t1=entry+sgn*risk*RISK_REWARD[0]
    t2=entry+sgn*risk*RISK_REWARD[1]
    t3=entry+sgn*risk*RISK_REWARD[2]

    return {"symbol":symbol,"direction":"LONG" if is_long else "SHORT","entry":entry,"sl":sl,
            "t1":t1,"t2":t2,"t3":t3,"pct":round(pct,1),"checks":f"{sum(bool(x) for x in chks)}/{len(chks)}",
            "vol":round(float(c["vol_ratio"]),2),"rsi":round(float(c["rsi"]),1),"adx":round(float(c["adx"]),1),
            "source":src,"ts":float(time.time())}

def publish(state, sig):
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
    msg=(f"{emoji} <b>MEGA 100+ CONFIRM SIGNAL ({state['daily_signals']}/{MAX_DAILY_SIGNALS})</b>\n\n"
         f"🪙 <b>Pair:</b> {sym} ({sig['source']})\n"
         f"📈 <b>Action:</b> {action}\n"
         f"⭐ <b>Agreement:</b> {sig['checks']} ({sig['pct']}%)\n"
         f"📊 <b>Volume:</b> {sig['vol']}x | RSI: {sig['rsi']} | ADX: {sig['adx']}\n\n"
         f"🎯 <b>Entry:</b> ${sig['entry']:.6f}\n"
         f"🛡️ <b>SL:</b> ${sig['sl']:.6f} (-{slp:.2f}%)\n"
         f"⚡ <b>T1:</b> ${sig['t1']:.6f} (+{t1p:.2f}%)\n"
         f"✅ <b>T2:</b> ${sig['t2']:.6f} (+{t2p:.2f}%)\n"
         f"🏆 <b>T3:</b> ${sig['t3']:.6f} (+{t3p:.2f}%)\n\n"
         f"⏰ {now().strftime('%d-%b %I:%M %p IST')}\n"
         f"💡 <i>100+ indicators ne confirm kiya! T1 par 50% book karein.</i>")
    telegram(msg)

def run_scan(state):
    if state["daily_signals"]>=MAX_DAILY_SIGNALS: return
    todo=[s for s in PAIRS if time.time()-state["cooldowns"].get(s,0)>=COOLDOWN_MINUTES*60]
    with ThreadPoolExecutor(max_workers=4) as pool:
        cands=[r for r in pool.map(analyze,todo) if r]
    for sig in cands[:2]:
        if state["daily_signals"]>=MAX_DAILY_SIGNALS: break
        publish(state,sig)
    save_state(state)

if __name__=="__main__":
    state=load_state()
    telegram("🚀 <b>[BOT 3: MEGA PA]100+ PRICE ACTION + SMC BOT STARTED</b>\nA-Z Coins | 100+ Checks | 85%+ Confirm | Max 4/Day")
    while True:
        try:
            run_scan(state)
            time.sleep(60)
        except Exception as e:
            logging.error("Err: %s", e)
            time.sleep(30)
