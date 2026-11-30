import openpyxl

wb = openpyxl.load_workbook("DatasetLitoral.xlsx", read_only=True)
print("ABAS:", wb.sheetnames)

for nome_aba in wb.sheetnames:
    ws = wb[nome_aba]
    print(f"\n--- ABA: {nome_aba} ---")
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        print(row)
        if i == 10:
            break
wb.close()