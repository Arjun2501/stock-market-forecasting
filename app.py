import streamlit as st
import yfinance as yf
import plotly.graph_objects as go

st.title("Real-Time Stock Market Forecasting")

ticker = st.sidebar.selectbox(
    "Select Stock",
    ['AAPL', 'MSFT', 'GOOGL', 'TSLA']
)

df = yf.download(
    ticker,
    start='2023-01-01'
)

fig = go.Figure()

fig.add_trace(
    go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close']
    )
)

st.plotly_chart(fig)

st.write(df.tail())