# predict.py
import argparse
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from joblib import load as joblib_load

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to the SAME clean CSV used in build_dataset")
    ap.add_argument("--npz", default="prepared.npz", help="Path to prepared.npz (has feature_cols & window)")
    ap.add_argument("--scaler", default="scaler.pkl", help="Path to scaler.pkl (saved alongside training)")
    ap.add_argument("--model", default="lstm_model.h5", help="Path to trained model (.h5)")
    ap.add_argument("--plot", default="next_prediction.png", help="Output plot filename")
    ap.add_argument("--window", type=int, default=None, help="(Optional) override window length")
    args = ap.parse_args()

    # ----- 1) Load meta from npz -----
    meta = np.load(args.npz, allow_pickle=True)
    feature_cols = meta["feature_cols"].tolist()  # target is first
    meta_window = int(meta["window"][0])
    window = args.window if args.window is not None else meta_window

    # ----- 2) Read CSV (headerless-safe) -----
    # ابتدا بدون هدر بخوان تا اگر هدر نبود شکست نخورد
    df_raw = pd.read_csv(args.csv, header=None)
    # اگر ستون‌ها = 1 (Datetime) + تعداد فیچرها بود، نام‌ها را تنظیم کن
    if df_raw.shape[1] == len(feature_cols) + 1:
        df_raw.columns = ["Datetime"] + feature_cols
    else:
        # تلاش دوباره با هدر
        df_raw = pd.read_csv(args.csv)
        # اگر هنوز ستون‌های لازم نبودند، خطا بده
        have = [c.lower() for c in df_raw.columns]
        needed0 = feature_cols[0].lower()
        if needed0 not in have:
            raise ValueError(
                f"CSV columns do not match expected feature_cols.\n"
                f"Expected (excluding Datetime): {feature_cols}\n"
                f"Found: {df_raw.columns.tolist()}"
            )

    # ----- 3) Sort by datetime if available -----
    if "Datetime" in df_raw.columns:
        df_raw["Datetime"] = pd.to_datetime(df_raw["Datetime"], errors="coerce")
        df_raw = df_raw.dropna(subset=["Datetime"]).sort_values("Datetime").reset_index(drop=True)

    # ----- 4) Build numeric feature matrix in EXACT order -----
    feats_df = df_raw[feature_cols].apply(pd.to_numeric, errors="coerce").dropna()
    if feats_df.empty:
        raise ValueError("After numeric conversion/dropna, no rows remain. Check your CSV contents.")
    feats = feats_df.values

    # ----- 5) Load scaler & model -----
    scaler = joblib_load(args.scaler)   # joblib-friendly
    model = load_model(args.model, compile=False)

    # ----- 6) Scale & make last window -----
    scaled = scaler.transform(feats)
    if len(scaled) < window:
        raise ValueError(f"Not enough rows ({len(scaled)}) for window={window}.")
    last_win = scaled[-window:]              # (window, n_features)
    inp = np.expand_dims(last_win, axis=0)   # (1, window, n_features)

    # ----- 7) Predict next step for target (= feature_cols[0]) -----
    y_scaled = model.predict(inp)
    tmp = np.zeros((1, scaled.shape[1]))
    tmp[0, 0] = y_scaled[0, 0]
    y_next = scaler.inverse_transform(tmp)[0, 0]
    target_name = feature_cols[0]

    if "Datetime" in df_raw.columns and len(df_raw) > 0:
        print(f"Last timestamp: {df_raw['Datetime'].iloc[-1]}")
    print(f"🔮 Next {target_name} prediction: {y_next:.6f}")

    # ----- 8) Plot (window actual + next point) -----
    try:
        import matplotlib.pyplot as plt
        block = np.zeros_like(scaled[-window:])
        block[:, 0] = scaled[-window:, 0]  # only target column
        last_actual = scaler.inverse_transform(block)[:, 0]
        xs = list(range(len(last_actual)))
        plt.figure(figsize=(10, 4))
        plt.plot(xs, last_actual, label=f"Window {target_name} (actual)")
        plt.scatter([len(last_actual)], [y_next], marker='x', s=80, label="Next prediction")
        plt.title(f"Next-step prediction for {target_name}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(args.plot)
        print(f"📊 Plot saved to {args.plot}")
    except Exception as e:
        print("Plot skipped:", e)

if __name__ == "__main__":
    main()