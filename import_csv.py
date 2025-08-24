import pandas as pd

# مسیر فایل اصلاح شده‌ات رو اینجا بزار
file_path = r"C:\Users\sina\Desktop\Ai Crypto\btc_usd_fixed.csv"

# فایل CSV رو بخون
df = pd.read_csv(file_path)

# چند سطر اول رو ببین
print(df.head())