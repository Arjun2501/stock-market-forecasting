import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from ta.trend import SMAIndicator
from ta.momentum import RSIIndicator

# ==========================
# CREATE SEQUENCES
# ==========================

def create_sequences(data, window_size):

    X = []
    y = []

    for i in range(window_size, len(data)):

        X.append(data[i-window_size:i])

        y.append(data[i][0])

    return np.array(X), np.array(y)

# ==========================
# LOAD STOCK DATA
# ==========================

def load_stock_data():

    # DOWNLOAD DATA
    df = yf.download(
        'AAPL',
        start='2018-01-01',
        end='2024-01-01',
        auto_adjust=True
    )

    # KEEP REQUIRED COLUMNS
    df = df[['Close', 'Volume']]

    # CONVERT TO 1D SERIES
    close_series = df['Close'].squeeze()

    # TECHNICAL INDICATORS
    df['SMA_20'] = SMAIndicator(
        close=close_series,
        window=20
    ).sma_indicator()

    df['RSI'] = RSIIndicator(
        close=close_series,
        window=14
    ).rsi()

    # REMOVE NULL VALUES
    df.dropna(inplace=True)

    # FEATURES
    features = [
        'Close',
        'Volume',
        'SMA_20',
        'RSI'
    ]

    # SCALE DATA
    scaler = MinMaxScaler()

    scaled_data = scaler.fit_transform(
        df[features]
    )

    # CREATE SEQUENCES
    X, y = create_sequences(
        scaled_data,
        60
    )

    # TRAIN TEST SPLIT
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        shuffle=False
    )

    return X_train, X_test, y_train, y_test, scaler