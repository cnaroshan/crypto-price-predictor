import pandas as pd

# مسیر فایل csv که دانلود کردی رو به جای "path_to_file.csv" بگذار
file_path = "C:/Users/sina/Desktop/Ai Crypto/btc_usd_1h.csv"

# فایل را بدون هدر بخوان و نگاهی به 20 خط اول بنداز
df = pd.read_csv(file_path, header=None)
print(df.head(20))

# چون ساختار فایل پیچیده و چند سطری است، 
# فرض می‌کنیم سطر 5، سطر 6 و 7 شامل هدرهای اصلی هستند
# آنها را بخوان و ترکیب کن

header1 = pd.read_csv(file_path, nrows=1, header=None).values.flatten()
header2 = pd.read_csv(file_path, skiprows=1, nrows=1, header=None).values.flatten()
header3 = pd.read_csv(file_path, skiprows=2, nrows=1, header=None).values.flatten()

print("Header1:", header1)
print("Header2:", header2)
print("Header3:", header3)

# سپس داده‌ها را از سطر 3 به بعد بخوان و ستون‌ها را تنظیم کن
df_data = pd.read_csv(file_path, skiprows=3, header=None)

# هدر درست را تنظیم کن (این فقط یک نمونه است، باید با داده‌های واقعی تطبیق بدهی)
correct_header = ['Datetime', 'Price', 'Close', 'High', 'Low', 'Open', 'Volume']

# چون حجم داده‌ها و ستون‌ها ممکن است بیشتر یا کمتر باشد،
# باید بررسی کنی که تعداد ستون‌ها چقدر است
print("Shape of data:", df_data.shape)

# ستون‌های اضافی را حذف یا اصلاح کن تا به correct_header بخورد
df_data = df_data.iloc[:, :len(correct_header)]
df_data.columns = correct_header

print(df_data.head())

# حالا می‌توانی این دیتافریم را ذخیره کنی
df_data.to_csv("corrected_btc_usd.csv", index=False)