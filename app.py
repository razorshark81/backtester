import streamlit as st
import plotly.graph_objects as go
from datetime import datetime, timedelta

from data import get_historical_data
from engine import run_options_backtest
from strategies import run_sma_crossover_stock, run_buy_and_hold_stock

st.set_page_config(page_title="Options & Stock Backtester", layout="wide")

st.title("Simple Stock & Options Backtester")
st.markdown("Uses `yfinance` for free data and Black-Scholes for options simulation.")

# Sidebar settings
with st.sidebar:
    st.header("Settings")
    
    asset_class = st.selectbox("Asset Class", ["Stock", "Options"])
    
    ticker = st.text_input("Ticker Symbol", value="SPY").upper()
    
    # Default 5 years of data
    end_date = datetime.today()
    start_date = end_date - timedelta(days=365 * 5)
    
    col1, col2 = st.columns(2)
    with col1:
        s_date = st.date_input("Start Date", value=start_date)
    with col2:
        e_date = st.date_input("End Date", value=end_date)
        
    initial_capital = st.number_input("Initial Capital ($)", value=10000, step=1000)

    st.divider()
    
    # Strategy specific params
    if asset_class == "Stock":
        strategy = st.selectbox("Strategy", ["SMA Crossover (50/200)", "Buy and Hold"])
    else:
        st.subheader("Options Settings")
        option_type = st.selectbox("Type", ["call", "put"])
        dte = st.slider("Days to Expiration (DTE)", min_value=1, max_value=365, value=30, step=1)
        strike_offset = st.slider("Strike Offset (%)", min_value=-20.0, max_value=20.0, value=0.0, step=1.0, 
                                  help="0% = ATM. +5% = OTM for calls, ITM for puts.")
        risk_free = st.number_input("Risk Free Rate", value=0.05, step=0.01)

run_button = st.sidebar.button("Run Backtest", type="primary", use_container_width=True)

if run_button:
    with st.spinner("Fetching data and running backtest..."):
        try:
            # 1. Fetch data
            df = get_historical_data(ticker, s_date.strftime("%Y-%m-%d"), e_date.strftime("%Y-%m-%d"))
            
            # 2. Run Engine
            if asset_class == "Stock":
                if strategy == "SMA Crossover (50/200)":
                    res = run_sma_crossover_stock(df, initial_capital)
                else:
                    res = run_buy_and_hold_stock(df, initial_capital)
            else:
                res = run_options_backtest(
                    df=df,
                    initial_capital=initial_capital,
                    option_type=option_type,
                    dte=dte,
                    strike_offset_pct=strike_offset / 100.0,
                    risk_free_rate=risk_free
                )
            
            # 3. Metrics
            final_equity = res['Equity'].iloc[-1]
            total_return = (final_equity - initial_capital) / initial_capital * 100
            max_dd = res['Drawdown'].min() * 100
            
            m1, m2, m3 = st.columns(3)
            m1.metric("Final Equity", f"${final_equity:,.2f}")
            m2.metric("Total Return", f"{total_return:,.2f}%")
            m3.metric("Max Drawdown", f"{max_dd:,.2f}%")
            
            # 4. Charts
            st.subheader("Equity Curve")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=res.index, y=res['Equity'], mode='lines', name='Strategy Equity'))
            
            # Add stock performance for comparison (scaled to initial capital)
            stock_perf = df['Close'] / df['Close'].iloc[0] * initial_capital
            fig.add_trace(go.Scatter(x=df.index, y=stock_perf, mode='lines', name=f'{ticker} Buy & Hold', 
                                     line=dict(dash='dash', color='gray')))
            
            fig.update_layout(height=500, template='plotly_white', hovermode='x unified')
            st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("Drawdown")
            fig_dd = go.Figure()
            fig_dd.add_trace(go.Scatter(x=res.index, y=res['Drawdown'] * 100, fill='tozeroy', name='Drawdown', line=dict(color='red')))
            fig_dd.update_layout(height=250, template='plotly_white', yaxis_title="Drawdown (%)")
            st.plotly_chart(fig_dd, use_container_width=True)
            
        except Exception as e:
            st.error(f"An error occurred: {e}")
