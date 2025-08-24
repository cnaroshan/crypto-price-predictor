# build_dataset.py
import argparse, pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def infer_columns(df):
    cols = [c.lower() for c in df.columns.astype(str)]
    # اگر هیچ هدر استانداردی نبود، فرض: Datetime + 5 عدد (Price, Close, High, Low, Open)
    if 'datetime' not in cols:
        df.columns = ['Datetime','Price','Close','High','Low','Open'][:len(df.columns)]
    return df

def make_sequences(arr, window):
    X, y = [], []
    for i in range(window, len(arr)):
        X.append(arr[i-window:i, :])
        y.append(arr[i, 0])  # ستون 0 را تارگت می‌گیریم (بعداً می‌گذاریم تارگت اول باشد)
    return np.array(X), np.array(y)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="مسیر فایل CSV")
    ap.add_argument("--window", type=int, default=60, help="طول پنجره زمانی")
    ap.add_argument("--out_npz", default="prepared.npz")
    ap.add_argument("--out_scaler", default="scaler.pkl")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df = infer_columns(df)

    # استانداردسازی نام ستون‌ها
    cols = {c: c.strip() for c in df.columns}
    df.rename(columns=cols, inplace=True)

    # پارس تاریخ
    if 'Datetime' in df.columns:
        df['Datetime'] = pd.to_datetime(df['Datetime'], errors='coerce')
        df = df.sort_values('Datetime')

    # تبدیل عددی بقیه ستون‌ها
    numeric_candidates = [c for c in df.columns if c.lower() not in ['datetime']]
    for c in numeric_candidates:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    # حذف ردیف‌های خراب
    df = df.dropna().reset_index(drop=True)

    # انتخاب تارگت
    target_col = 'Close' if 'Close' in df.columns else ('Price' if 'Price' in df.columns else None)
    if target_col is None:
        raise ValueError("ستون‌های Close/Price پیدا نشد. لطفاً یکی از این‌ها در CSV باشد.")

    # ترتیب ستون‌ها: تارگت اول باشد
    feature_cols = [target_col]
    for c in ['Open','High','Low','Price','Close','Volume']:
        if c in df.columns and c not in feature_cols:
            feature_cols.append(c)
    # حذف تکراری‌ها و نگه داشتن فقط ستون‌های موجود
    seen = set()
    feature_cols = [c for c in feature_cols if not (c in seen or seen.add(c))]
    features = df[feature_cols].values

    # Split زمانی
    n = len(features)
    train_end = int(n*0.7)
    val_end = int(n*0.85)
    train, val, test = features[:train_end], features[train_end:val_end], features[val_end:]

    # Scale با فیت روی train
    scaler = MinMaxScaler()
    scaler.fit(train)
    train_s = scaler.transform(train)
    val_s = scaler.transform(val)
    test_s = scaler.transform(test)

    # ساخت سکانس‌ها
    X_train, y_train = make_sequences(train_s, args.window)
    # برای val/test باید از ابتدای هر بخش پنجره داشته باشیم:
    X_val, y_val = make_sequences(val_s, args.window) if len(val_s) > args.window else (np.empty((0, args.window, train_s.shape[1])), np.empty((0,)))
    X_test, y_test = make_sequences(test_s, args.window) if len(test_s) > args.window else (np.empty((0, args.window, train_s.shape[1])), np.empty((0,)))

    # ذخیره
    np.savez(args.out_npz,
             X_train=X_train, y_train=y_train,
             X_val=X_val, y_val=y_val,
             X_test=X_test, y_test=y_test,
             feature_cols=np.array(feature_cols),
             window=np.array([args.window]))
    with open(args.out_scaler, "wb") as f:
        pickle.dump(scaler, f)

    print("✅ Dataset saved:", args.out_npz, "| Scaler saved:", args.out_scaler)
    print("Shapes:",
          "X_train", X_train.shape, "X_val", X_val.shape, "X_test", X_test.shape)
    print("Features:", feature_cols)
    print("Target:", target_col)

if __name__ == "__main__":
    main()