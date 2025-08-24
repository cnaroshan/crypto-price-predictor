import yfinance as yf
import pandas as pd
import sys

def fetch_yahoo_data(symbol, interval, period, filename):
    # دانلود داده از یاهو
    data = yf.download(tickers=symbol, interval=interval, period=period)
    # ذخیره در CSV
    data.to_csv(filename)
    print(f"✅ Data saved to {filename}")

if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python fetch_yahoo.py SYMBOL INTERVAL PERIOD OUTPUT.csv")
        print("Example: python fetch_yahoo.py BTC-USD 1h 60d btc_usd_1h.csv")
        sys.exit(1)

    symbol = sys.argv[1]      # مثل BTC-USD
    interval = sys.argv[2]    # مثل 1h یا 1d
    period = sys.argv[3]      # مثل 60d یا 1y
    filename = sys.argv[4]    # اسم فایل خروجی

    fetch_yahoo_data(symbol, interval, period, filename)