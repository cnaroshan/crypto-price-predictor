# prepare_data.py
# usage: python prepare_data.py btc_usdt_1h.csv prepared.npz --window 60
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import sys
import argparse

def add_indicators(df):
    # simple indicators (SMA, EMA, RSI)
    df = df.copy()
    df['sma_10'] = df['close'].rolling(10).mean()
    df['ema_10'] = df['close'].ewm(span=10, adjust=False).mean()
    # RSI simple
    delta = df['close'].diff()
    up = delta.clip(lower=0)
    down = -1*delta.clip(upper=0)
    roll_up = up.rolling(14).mean()
    roll_down = down.rolling(14).mean()
    rs = roll_up / (roll_down+1e-9)
    df['rsi_14'] = 100 - (100 / (1 + rs))
    df.fillna(method='bfill', inplace=True)
    return df

def make_sequences(values, window):
    X, y = [], []
    for i in range(window, len(values)):
        X.append(values[i-window:i])
        y.append(values[i, 0])  # predict close
    return np.array(X), np.array(y)

def main(input_csv, out_npz, window=60, features=['close']):
    df = pd.read_csv(input_csv, parse_dates=['ts'])
    df.sort_values('ts', inplace=True)
    df = add_indicators(df)
    # choose features
    if 'all' in features:
        feats = ['close','open','high','low','volume','sma_10','ema_10','rsi_14']
    else:
        # map simple names
        feats = []
        for f in features:
            if f == 'close':
                feats.append('close')
            elif f == 'ohlcv':
                feats += ['open','high','low','close','volume']
            else:
                feats.append(f)
    data = df[feats].values
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)
    X, y = make_sequences(scaled, window)
    # split (time-based)
    n = len(X)
    train_end = int(n*0.7)
    val_end = int(n*0.85)
    np.savez(out_npz,
             X_train=X[:train_end], y_train=y[:train_end],
             X_val=X[train_end:val_end], y_val=y[train_end:val_end],
             X_test=X[val_end:], y_test=y[val_end:],
             scaler_min=scaler.data_min_, scaler_max=scaler.data_max_,
             feats=feats)
    print("Saved prepared data to", out_npz)
    print("Shapes:", X.shape, y.shape)

if name == 'main':
    parser = argparse.ArgumentParser()
    parser.add_argument('input_csv')
    parser.add_argument('out_npz')
    parser.add_argument('--window', type=int, default=60)
    parser.add_argument('--features', nargs='+', default=['close'])
    args = parser.parse_args()
    main(args.input_csv, args.out_npz, args.window, args.features)