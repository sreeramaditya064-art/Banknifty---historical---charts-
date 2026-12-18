import io, json, zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="BANKNIFTY Historical Charts", page_icon="📈", layout="wide")
DATA_DIR=Path("data")
DATA_DIR.mkdir(exist_ok=True)
STATE_FILE=DATA_DIR/"download_state.json"

st.title("📈 BANKNIFTY Historical Futures Charts")
st.caption("Android-friendly chart viewer • Individual expired futures contracts • Manual analysis only")

with st.expander("Important information", expanded=False):
    st.markdown("""
- This tool is for chart viewing and manual analysis only. It does not backtest or place orders.
- It requests individual expired futures contracts from FYERS, not the BANKNIFTY1! continuous chart.
- FYERS Standard expired intraday request limits apply. The downloader processes a limited batch and remembers completed contracts.
- FYERS access tokens expire daily at 6:30 AM. Use the sidebar to generate a fresh token after expiry.
- If deployed on free cloud hosting, local files may not persist permanently. Download backups regularly.
""")

def load_state():
    if STATE_FILE.exists():
        try: return json.loads(STATE_FILE.read_text())
        except Exception: pass
    return {"done":[],"failed":[]}

def save_state(state):
    STATE_FILE.write_text(json.dumps(state,indent=2))

def get_fyers(client_id, token):
    from fyers_apiv3 import fyersModel
    return fyersModel.FyersModel(client_id=client_id,is_async=False,token=token,log_path="")

def checked(resp,label):
    if not isinstance(resp,dict): raise RuntimeError(f"{label}: unexpected API response: {resp}")
    if resp.get("s")=="error" or resp.get("code") not in (None,200,201):
        raise RuntimeError(f"{label}: {resp.get('message',resp)}")
    return resp

def get_expiries(fyers, underlying, start, end):
    expiries=[]
    cur=pd.Timestamp(start); last=pd.Timestamp(end)
    while cur<=last:
        chunk_end=min(cur+pd.Timedelta(days=364),last)
        req={"symbol":underlying,"range_from":cur.strftime("%Y-%m-%d"),
             "range_to":chunk_end.strftime("%Y-%m-%d"),"date_format":"1"}
        resp=checked(fyers.expiry_dates(req),"Expiry dates")
        values=resp.get("data",{}).get("expiry_dates",{}).get("futures",[])
        expiries.extend(values)
        cur=chunk_end+pd.Timedelta(days=1)
    return sorted(set(expiries))

def get_contract_symbol(fyers, underlying, expiry):
    resp=checked(fyers.history_underlying_symbols({"symbol":underlying,"expiry_date":expiry}),"Contract discovery")
    contracts=resp.get("data",{}).get("contracts",{}).get("futures",[])
    if not contracts: return None
    return contracts[0]

def fetch_candles(fyers,symbol,start,end,include_oi):
    req={"symbol":symbol,"resolution":"5","date_format":"1",
         "range_from":start,"range_to":end,"include_oi":"1" if include_oi else "0",
         "include_greeks":"0"}
    resp=checked(fyers.fno_historical_data(req),f"Historical data {symbol}")
    candles=resp.get("candles",[])
    columns=resp.get("columns",["timestamp","open","high","low","close","volume"])
    if not candles: return pd.DataFrame()
    d=pd.DataFrame(candles,columns=columns)
    d["datetime"]=pd.to_datetime(d["timestamp"],unit="s",utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d["contract"]=symbol
    keep=["datetime","open","high","low","close","volume"]
    for c in ["open_interest","oi"]:
        if c in d.columns:
            d=d.rename(columns={c:"open_interest"})
            if "open_interest" not in keep: keep.append("open_interest")
            break
    keep.append("contract")
    for c in keep:
        if c not in d.columns: d[c]=np.nan
    return d[keep].sort_values("datetime").reset_index(drop=True)

def add_indicators(d, atr_len, ema_periods, rsi_len, adx_len):
    x=d.copy()
    high=x["high"].astype(float); low=x["low"].astype(float); close=x["close"].astype(float)
    prev=close.shift(1)
    tr=pd.concat([high-low,(high-prev).abs(),(low-prev).abs()],axis=1).max(axis=1)
    x[f"ATR {atr_len}"]=tr.ewm(alpha=1/atr_len,adjust=False,min_periods=atr_len).mean()
    for n in ema_periods:
        x[f"EMA {n}"]=close.ewm(span=n,adjust=False).mean()
    delta=close.diff()
    gain=delta.clip(lower=0).ewm(alpha=1/rsi_len,adjust=False,min_periods=rsi_len).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/rsi_len,adjust=False,min_periods=rsi_len).mean()
    rs=gain/loss.replace(0,np.nan)
    x[f"RSI {rsi_len}"]=100-100/(1+rs)
    # Session VWAP resets every date in exchange-local time
    typical=(high+low+close)/3
    vol=x["volume"].fillna(0).astype(float)
    days=x["datetime"].dt.date
    x["VWAP"]=(typical*vol).groupby(days).cumsum()/vol.groupby(days).cumsum().replace(0,np.nan)
    # Wilder ADX
    up=high.diff(); down=-low.diff()
    plus_dm=up.where((up>down)&(up>0),0.0)
    minus_dm=down.where((down>up)&(down>0),0.0)
    atr=tr.ewm(alpha=1/adx_len,adjust=False,min_periods=adx_len).mean()
    plus_di=100*plus_dm.ewm(alpha=1/adx_len,adjust=False,min_periods=adx_len).mean()/atr.replace(0,np.nan)
    minus_di=100*minus_dm.ewm(alpha=1/adx_len,adjust=False,min_periods=adx_len).mean()/atr.replace(0,np.nan)
    dx=100*(plus_di-minus_di).abs()/(plus_di+minus_di).replace(0,np.nan)
    x[f"ADX {adx_len}"]=dx.ewm(alpha=1/adx_len,adjust=False,min_periods=adx_len).mean()
    # Supertrend (standard ATR bands)
    st_atr=atr
    mid=(high+low)/2
    upper=mid+3*st_atr
    lower_band=mid-3*st_atr
    final_upper=upper.copy(); final_lower=lower_band.copy()
    for i in range(1,len(x)):
        if pd.isna(st_atr.iloc[i]): continue
        if pd.isna(final_upper.iloc[i-1]): continue
        final_upper.iloc[i]=upper.iloc[i] if (upper.iloc[i]<final_upper.iloc[i-1] or close.iloc[i-1]>final_upper.iloc[i-1]) else final_upper.iloc[i-1]
        final_lower.iloc[i]=lower_band.iloc[i] if (lower_band.iloc[i]>final_lower.iloc[i-1] or close.iloc[i-1]<final_lower.iloc[i-1]) else final_lower.iloc[i-1]
    st_line=pd.Series(index=x.index,dtype=float)
    trend_up=True
    for i in range(len(x)):
        if pd.isna(st_atr.iloc[i]): continue
        if i>0 and not pd.isna(st_line.iloc[i-1]):
            if trend_up and close.iloc[i]<final_lower.iloc[i]: trend_up=False
            elif (not trend_up) and close.iloc[i]>final_upper.iloc[i]: trend_up=True
        st_line.iloc[i]=final_lower.iloc[i] if trend_up else final_upper.iloc[i]
    x["Supertrend 10,3"]=st_line
    return x

# Connection settings and individual-app authentication
st.sidebar.header("FYERS connection")
client_id=st.sidebar.text_input("FYERS App ID",placeholder="Your App ID")
secret_key=st.sidebar.text_input(
    "FYERS Secret ID", type="password",
    help="Your app secret is used only in this app session. Never put it in GitHub or share it."
)
redirect_uri="https://trade.fyers.in/api-login/redirect-uri/index.html"

# Keep the daily token in this browser session only; it is not written to disk.
if "fyers_access_token" not in st.session_state:
    st.session_state["fyers_access_token"] = ""
if "fyers_oauth_state" not in st.session_state:
    import secrets
    st.session_state["fyers_oauth_state"] = secrets.token_urlsafe(18)

with st.sidebar.expander("Connect / renew FYERS access", expanded=False):
    st.caption("FYERS access tokens expire daily at 6:30 AM. Generate a fresh token after expiry.")
    if st.button("Generate FYERS login link", use_container_width=True,
                 disabled=not (client_id.strip() and secret_key.strip())):
        try:
            from fyers_apiv3 import fyersModel
            auth_session = fyersModel.SessionModel(
                client_id=client_id.strip(),
                secret_key=secret_key.strip(),
                redirect_uri=redirect_uri,
                response_type="code",
                grant_type="authorization_code",
                state=st.session_state["fyers_oauth_state"],
            )
            st.session_state["fyers_auth_url"] = auth_session.generate_authcode()
            st.success("Login link created. Open it, sign in to FYERS, then return here.")
        except Exception as e:
            st.error(f"Could not create login link: {e}")
    if st.session_state.get("fyers_auth_url"):
        st.markdown(f"[Open FYERS login and approve this app]({st.session_state['fyers_auth_url']})")
        st.caption("After login, FYERS redirects to its redirect page. Copy the auth_code and state values from that page's address bar.")
        auth_code_input = st.text_input("Authorization code (auth_code)", type="password")
        returned_state = st.text_input("Returned state")
        if st.button("Exchange code for access token", use_container_width=True,
                     disabled=not (auth_code_input.strip() and returned_state.strip() and secret_key.strip())):
            if returned_state.strip() != st.session_state["fyers_oauth_state"]:
                st.error("State did not match. Generate a new login link and try again.")
            else:
                try:
                    from fyers_apiv3 import fyersModel
                    token_session = fyersModel.SessionModel(
                        client_id=client_id.strip(),
                        secret_key=secret_key.strip(),
                        redirect_uri=redirect_uri,
                        response_type="code",
                        grant_type="authorization_code",
                    )
                    token_session.set_token(auth_code_input.strip())
                    token_response = token_session.generate_token()
                    if isinstance(token_response, dict) and token_response.get("access_token"):
                        st.session_state["fyers_access_token"] = token_response["access_token"]
                        st.session_state["fyers_auth_url"] = ""
                        st.success("FYERS access token received for this browser session.")
                        st.rerun()
                    else:
                        st.error(f"FYERS did not return an access token: {token_response}")
                except Exception as e:
                    st.error(f"Token exchange failed: {e}")

# Manual token entry remains available as a fallback.
token=st.sidebar.text_input(
    "Current access token", type="password",
    value=st.session_state.get("fyers_access_token", ""),
    help="You can paste a daily token manually, or use Connect / renew above. Never share it."
)
if token.strip():
    st.session_state["fyers_access_token"] = token.strip()
underlying=st.sidebar.text_input("BANKNIFTY underlying symbol",value="NSE:NIFTYBANK-INDEX")
fyers=None
if client_id.strip() and token.strip():
    try:
        fyers=get_fyers(client_id.strip(),token.strip())
        st.sidebar.success("FYERS credentials entered")
    except Exception as e: st.sidebar.error(str(e))

st.sidebar.header("Download period")
today=date.today()
start=st.sidebar.date_input("From",value=today-timedelta(days=730),max_value=today)
end=st.sidebar.date_input("To",value=today-timedelta(days=1),max_value=today)
if start>end: st.sidebar.error("Start date must be before end date.")

tab_download,tab_charts,tab_instructions=st.tabs(["Download contracts","Charts & indicators","Setup"])

with tab_download:
    st.subheader("Download individual expired futures contracts")
    st.info("The FYERS Standard expired-intraday request quota applies. Download in batches, then return after the quota resets. Each contract is saved separately.")
    if st.button("Discover expiries and contracts",disabled=(fyers is None or start>end),use_container_width=True):
        try:
            with st.spinner("Discovering expiry dates and contract symbols…"):
                expiries=get_expiries(fyers,underlying,str(start),str(end))
                queue=[]; prev=None
                for exp in expiries:
                    sym=get_contract_symbol(fyers,underlying,exp)
                    range_from=max(pd.Timestamp(start),pd.Timestamp(prev)+pd.Timedelta(days=1) if prev else pd.Timestamp(start))
                    range_to=min(pd.Timestamp(end),pd.Timestamp(exp))
                    if sym and range_from<=range_to:
                        queue.append({"expiry":exp,"symbol":sym,"from":range_from.strftime("%Y-%m-%d"),"to":range_to.strftime("%Y-%m-%d")})
                    prev=exp
                st.session_state["queue"]=queue
            st.success(f"Found {len(queue)} contracts.")
        except Exception as e: st.error(str(e))
    queue=st.session_state.get("queue",[])
    if queue:
        st.dataframe(pd.DataFrame(queue),use_container_width=True,hide_index=True)
        state=load_state()
        pending=[c for c in queue if c["symbol"] not in state["done"]]
        st.write(f"Downloaded: {len(queue)-len(pending)} • Remaining: {len(pending)}")
        batch=st.number_input("Requests this batch (FYERS Standard limit: 10/day)",min_value=1,max_value=10,value=10)
        if st.button("Download next batch",type="primary",disabled=(fyers is None or not pending),use_container_width=True):
            bar=st.progress(0); ok=0; errors=[]
            for i,c in enumerate(pending[:int(batch)]):
                try:
                    d=fetch_candles(fyers,c["symbol"],c["from"],c["to"],True)
                    if not d.empty:
                        safe=c["symbol"].replace(":","_").replace("/","_")
                        d.to_csv(DATA_DIR/f"{safe}.csv",index=False)
                        state["done"].append(c["symbol"]); ok+=1
                    else:
                        state["failed"].append({"symbol":c["symbol"],"error":"No candles returned"})
                except Exception as e:
                    state["failed"].append({"symbol":c["symbol"],"error":str(e)})
                    errors.append(f"{c['symbol']}: {e}")
                save_state(state); bar.progress((i+1)/min(int(batch),len(pending)))
            st.success(f"Downloaded {ok} contracts.")
            if errors: st.error("\n".join(errors))
            st.rerun()
        files=list(DATA_DIR.glob("NSE_*.csv"))
        if files:
            frames=[pd.read_csv(p,parse_dates=["datetime"]) for p in files]
            all_data=pd.concat(frames,ignore_index=True).drop_duplicates(["datetime","contract"]).sort_values("datetime")
            st.metric("Saved 5-minute candles",f"{len(all_data):,}")
            st.download_button("Download combined CSV",all_data.to_csv(index=False).encode(),"banknifty_futures_5m.csv","text/csv",use_container_width=True)
            buff=io.BytesIO()
            with zipfile.ZipFile(buff,"w",zipfile.ZIP_DEFLATED) as z:
                for p in files: z.write(p,p.name)
                z.writestr("combined.csv",all_data.to_csv(index=False))
                z.writestr("download_state.json",json.dumps(state,indent=2))
            st.download_button("Download backup ZIP",buff.getvalue(),"banknifty_contracts_backup.zip","application/zip",use_container_width=True)
        if state["failed"]:
            with st.expander("Download errors"): st.json(state["failed"][-20:])

with tab_charts:
    st.subheader("Interactive historical chart")
    uploaded=st.file_uploader("Upload combined CSV or contract CSV",type=["csv"])
    local=list(DATA_DIR.glob("NSE_*.csv"))
    data=None
    if uploaded:
        data=pd.read_csv(uploaded,parse_dates=["datetime"])
    elif local:
        data=pd.concat([pd.read_csv(p,parse_dates=["datetime"]) for p in local],ignore_index=True)
    if data is None or data.empty:
        st.info("Download contracts first, or upload a previously saved CSV.")
    else:
        data["datetime"]=pd.to_datetime(data["datetime"])
        contracts=sorted(data["contract"].dropna().unique()) if "contract" in data else []
        chosen=st.selectbox("Choose expiry contract",contracts) if contracts else None
        d=data[data["contract"]==chosen].copy() if chosen else data.copy()
        min_date=d.datetime.min().date(); max_date=d.datetime.max().date()
        cstart,cend=st.columns(2)
        with cstart: view_start=st.date_input("Chart from",value=min_date,min_value=min_date,max_value=max_date)
        with cend: view_end=st.date_input("Chart to",value=max_date,min_value=min_date,max_value=max_date)
        d=d[(d.datetime.dt.date>=view_start)&(d.datetime.dt.date<=view_end)].sort_values("datetime").reset_index(drop=True)
        st.caption(f"{chosen or 'Combined data'} · {len(d):,} candles · 5-minute timeframe · IST")
        left,right=st.columns(2)
        with left:
            ema_selected=st.multiselect("Overlay EMA",options=[9,20,50,100,200],default=[20,50,200])
            overlay_vwap=st.checkbox("Show session VWAP",value=True)
            overlay_supertrend=st.checkbox("Show Supertrend (10,3)",value=False)
        with right:
            atr_len=st.selectbox("ATR period",[7,10,14,20],index=2)
            rsi_len=st.selectbox("RSI period",[5,9,14,21],index=2)
            adx_len=st.selectbox("ADX period",[14,20],index=0)
            panels=st.multiselect("Indicator panels",["ATR","RSI","ADX","Volume","Open interest"],default=["ATR","Volume"])
        d=add_indicators(d,atr_len,ema_selected,rsi_len,adx_len)
        rows=1+len(panels)
        heights=[0.62]+[0.38/len(panels)]*len(panels) if panels else [1]
        fig=make_subplots(rows=rows,cols=1,shared_xaxes=True,vertical_spacing=0.025,row_heights=heights)
        fig.add_trace(go.Candlestick(x=d.datetime,open=d.open,high=d.high,low=d.low,close=d.close,name="BANKNIFTY FUT"),row=1,col=1)
        for n in ema_selected:
            fig.add_trace(go.Scatter(x=d.datetime,y=d[f"EMA {n}"],name=f"EMA {n}",mode="lines"),row=1,col=1)
        if overlay_vwap: fig.add_trace(go.Scatter(x=d.datetime,y=d.VWAP,name="VWAP",mode="lines"),row=1,col=1)
        if overlay_supertrend: fig.add_trace(go.Scatter(x=d.datetime,y=d["Supertrend 10,3"],name="Supertrend 10,3",mode="lines"),row=1,col=1)
        for ix,panel in enumerate(panels,start=2):
            if panel=="ATR": fig.add_trace(go.Scatter(x=d.datetime,y=d[f"ATR {atr_len}"],name=f"ATR {atr_len}"),row=ix,col=1)
            elif panel=="RSI":
                fig.add_trace(go.Scatter(x=d.datetime,y=d[f"RSI {rsi_len}"],name=f"RSI {rsi_len}"),row=ix,col=1)
                fig.add_hline(y=70,line_dash="dash",row=ix,col=1); fig.add_hline(y=30,line_dash="dash",row=ix,col=1)
            elif panel=="ADX": fig.add_trace(go.Scatter(x=d.datetime,y=d[f"ADX {adx_len}"],name=f"ADX {adx_len}"),row=ix,col=1)
            elif panel=="Volume": fig.add_trace(go.Bar(x=d.datetime,y=d.volume,name="Volume"),row=ix,col=1)
            elif panel=="Open interest" and "open_interest" in d:
                fig.add_trace(go.Scatter(x=d.datetime,y=d.open_interest,name="Open interest"),row=ix,col=1)
        fig.update_layout(height=max(600,350+150*len(panels)),xaxis_rangeslider_visible=False,
                          legend_orientation="h",margin=dict(l=5,r=5,t=35,b=5),hovermode="x unified")
        fig.update_xaxes(showgrid=True)
        fig.update_yaxes(showgrid=True)
        st.plotly_chart(fig,use_container_width=True,config={"scrollZoom":True,"displaylogo":False})
        st.download_button("Download this chart's data (CSV)",d.to_csv(index=False).encode(),"selected_contract_indicators.csv","text/csv",use_container_width=True)
        with st.expander("View candle data table"):
            st.dataframe(d,use_container_width=True,hide_index=True)

with tab_instructions:
    st.subheader("Set up on Android")
    st.markdown("""
1. Download the ZIP from ChatGPT and extract it.
2. Upload `app.py`, `requirements.txt`, and `README.md` to a new GitHub repository.
3. Deploy the repository at [Streamlit Community Cloud](https://share.streamlit.io/), selecting `app.py`.
4. Open the generated website in Android Chrome. Use **Add to Home screen** for an app-like shortcut.
5. Enter your FYERS App ID and Secret ID in the sidebar, then use Connect / renew FYERS access to authenticate. The Secret ID is not stored in the repository.
6. Discover contracts, download up to the allowed daily request quota, and repeat after the quota resets.
7. Download the backup ZIP regularly. Free cloud app storage may reset.

### Indicators available
- ATR with selectable period (default 14; Wilder/RMA calculation)
- RSI (5, 9, 14, 21)
- EMA (9, 20, 50, 100, 200)
- Session VWAP
- ADX (14 or 20)
- Supertrend (10,3)
- Volume and open interest panels

**Security:** Only enter your own FYERS credentials. Never share your Secret ID, access token, password or OTP. The access token is kept in the current Streamlit browser session and is not written to the repository or local data files. This app does not place orders.
""")
