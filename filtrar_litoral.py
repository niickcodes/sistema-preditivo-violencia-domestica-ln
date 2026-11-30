import openpyxl
import csv

# Códigos IBGE oficiais do Litoral Norte de SP
IBGE_LITORAL = {"3510500", "3520400", "3550704", "3555406"}
NOMES_LITORAL = {
    "CARAGUATATUBA", "ILHABELA", "UBATUBA",
    "SAO SEBASTIAO", "SÃO SEBASTIÃO", "S.SEBASTIAO", "S. SEBASTIAO"
}

wb = openpyxl.load_workbook("DatasetLitoral.xlsx", read_only=True)
ws = wb["Base de Dados"]

linhas_salvas = 0
rubricas = {}
cidades = {}

with open("litoral_norte_limpo.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            header = list(row)
            writer.writerow(header)
            idx_ibge = header.index("CODIGO_IBGE")
            idx_cidade = header.index("CIDADE")
            idx_circ = header.index("NOME_MUNICIPIO_CIRC")
            idx_rubrica = header.index("RUBRICA")
            continue

        ibge = str(row[idx_ibge]).strip() if row[idx_ibge] is not None else ""
        cidade = str(row[idx_cidade]).strip().upper() if row[idx_cidade] is not None else ""
        circ = str(row[idx_circ]).strip().upper() if row[idx_circ] is not None else ""

        if ibge in IBGE_LITORAL or cidade in NOMES_LITORAL or circ in NOMES_LITORAL:
            writer.writerow(row)
            linhas_salvas += 1
            
            c = cidade if cidade else circ
            cidades[c] = cidades.get(c, 0) + 1
            r = str(row[idx_rubrica])
            rubricas[r] = rubricas.get(r, 0) + 1

wb.close()

print(f"\nConcluído! Total de linhas salvas no Litoral Norte: {linhas_salvas}")
print("\nDistribuição por Cidade:", cidades)
print("\nTop 10 Rubricas (Crimes):")
for k, v in sorted(rubricas.items(), key=lambda x: x[1], reverse=True)[:10]:
    print(f"  {k}: {v}")