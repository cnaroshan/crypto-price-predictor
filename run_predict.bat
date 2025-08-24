@echo off
call ai-env\Scripts\activate
python predict.py --csv "C:\Users\sina\Desktop\Ai Crypto\btc_usd_fixed.csv" --npz prepared.npz --scaler scaler.pkl --model lstm_model.h5
pause