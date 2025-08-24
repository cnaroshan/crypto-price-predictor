# train_lstm.py
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import joblib

# ============================
# پارامترها
# ============================
parser = argparse.ArgumentParser()
parser.add_argument("--npz", type=str, required=True, help="Path to prepared .npz dataset")
parser.add_argument("--scaler", type=str, required=True, help="Path to saved scaler.pkl")
parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
parser.add_argument("--batch", type=int, default=32, help="Batch size")
parser.add_argument("--out", type=str, default="lstm_model.h5", help="Output model file")
args = parser.parse_args()

# ============================
# لود داده‌ها
# ============================
data = np.load(args.npz)
X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]

print("✅ Dataset loaded")
print("Train shape:", X_train.shape, y_train.shape)
print("Validation shape:", X_val.shape, y_val.shape)

# ============================
# ساخت مدل
# ============================
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(1)
])

model.compile(optimizer="adam", loss="mse")

# ============================
# آموزش
# ============================
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=args.epochs,
    batch_size=args.batch
)
model.save("lstm_model.keras")

# ============================
# ذخیره مدل و اسکیلر
# ============================
model.save(args.out)
print(f"✅ Model saved to {args.out}")

# اسکیلر رو دوباره ذخیره کن (اطمینان از سازگاری)
scaler = joblib.load(args.scaler)
joblib.dump(scaler, "scaler.pkl")
print("✅ Scaler saved to scaler.pkl")