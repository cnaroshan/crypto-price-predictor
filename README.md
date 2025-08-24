# Crypto Price Predictor (LSTM)

Simple LSTM-based model to predict next-step crypto price from hourly data.

## Features
- Dataset builder with scaling & time windows
- LSTM training with validation & checkpoint
- One-step ahead prediction & plots

## Project structure
# build_dataset.py   
# make prepared.npz + scaler.pkl train_lstm.py      
# train/validate, save model & plot predict.py         
# load model & predict next step requirements.txt

## Quickstart
`bash
python -m venv ai-env
ai-env\Scripts\activate
pip install -r requirements.txt

# Build dataset (edit CSV path)
python build_dataset.py --csv "btc_usd_fixed.csv" --window 60

# Train
python train_lstm.py --npz prepared.npz --scaler scaler.pkl --epochs 30 --batch 32

# Predict
python predict.py --csv "btc_usd_fixed.csv" --npz prepared.npz --scaler scaler.pkl --model lstm_model.h5

### LICENSE (MIT)