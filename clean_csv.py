import csv

input_file = "btc_usd_1h.csv"      # اسم فایل ورودی
output_file = "btc_usd_fixed.csv"  # اسم فایل خروجی

with open(input_file, 'r', newline='', encoding='utf-8') as infile, \
     open(output_file, 'w', newline='', encoding='utf-8') as outfile:

    reader = csv.reader(infile)
    writer = csv.writer(outfile)

    for row in reader:
        if len(row) == 6:  # فقط خطوطی که 6 ستون دارند را می‌نویسد
            writer.writerow(row)

print("فایل با حذف خطوط 7 ستونه ذخیره شد در:", output_file)