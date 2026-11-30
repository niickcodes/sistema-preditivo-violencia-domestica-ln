import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from lightgbm import LGBMClassifier

# Cria pasta para salvar os gráficos do artigo da SBC
os.makedirs("graficos", exist_ok=True)
sns.set_theme(style="whitegrid")

# ==========================================
# 1. CARREGAMENTO E LIMPEZA (SSP/SP)
# ==========================================
print("1) Carregando e limpando dados...")
df = pd.read_csv("litoral_norte_limpo.csv", low_memory=False)
total_bruto = len(df)

# Define a gravidade ANTES de deduplicar: Violência Física (1) vs. Ameaça (0)
df["VIOLENCIA_FISICA"] = df["RUBRICA"].isin(
    ["Lesão corporal (art. 129)", "Vias de fato (art. 21)"]
).astype(int)

# Ordena colocando Violência Física (1) primeiro, para nunca perder o crime mais grave
df = df.sort_values("VIOLENCIA_FISICA", ascending=False)

# Regra oficial da metodologia SSP/SP: remover duplicidades de BO
df = df.drop_duplicates(subset=["NOME_DELEGACIA", "ANO_BO", "NUM_BO"], keep="first").copy()
print(f"   Linhas brutas: {total_bruto} -> BOs únicos: {len(df)}")
print(f"   Violência Física: {df['VIOLENCIA_FISICA'].sum()} | Ameaça: {(df['VIOLENCIA_FISICA'] == 0).sum()}")

# Datas e variáveis temporais
df["DATA_OCORRENCIA_BO"] = pd.to_datetime(df["DATA_OCORRENCIA_BO"], errors="coerce")
df["MES"] = df["DATA_OCORRENCIA_BO"].dt.month
df["DIA_SEMANA"] = df["DATA_OCORRENCIA_BO"].dt.dayofweek  # 5=Sáb, 6=Dom
df["FIM_DE_SEMANA"] = df["DIA_SEMANA"].isin([5, 6]).astype(int)
df["ALTA_TEMPORADA"] = df["MES"].isin([12, 1, 2]).astype(int)

# Unifica HORA_OCORRENCIA_BO + DESCR_PERIODO em uma coluna limpa TURNO
def definir_turno(row):
    hora = str(row["HORA_OCORRENCIA_BO"]).strip()
    if hora and hora.upper() not in ["NULL", "NAN", "NONE", ""]:
        try:
            h = int(hora.split(":")[0])
            if 0 <= h < 6:
                return "Madrugada"
            elif 6 <= h < 12:
                return "Manhã"
            elif 12 <= h < 18:
                return "Tarde"
            else:
                return "Noite"
        except Exception:
            pass
    periodo = str(row["DESCR_PERIODO"]).strip().lower()
    if "madrugada" in periodo:
        return "Madrugada"
    if "manh" in periodo:
        return "Manhã"
    if "tarde" in periodo:
        return "Tarde"
    if "noite" in periodo:
        return "Noite"
    return "Não Informado"

df["TURNO"] = df.apply(definir_turno, axis=1)

# Limpeza de texto básica
for col in ["CIDADE", "BAIRRO", "DESCR_TIPOLOCAL", "DESCR_RELACIONAMENTO", "COR_CUTIS"]:
    df[col] = (
        df[col].fillna("Não Informado")
        .astype(str).str.strip()
        .replace({"NULL": "Não Informado", "None": "Não Informado", "": "Não Informado"})
    )

df["IDADE_PESSOA"] = pd.to_numeric(df["IDADE_PESSOA"], errors="coerce")
df["IDADE_PESSOA"] = df["IDADE_PESSOA"].fillna(df["IDADE_PESSOA"].median())

df.to_csv("litoral_norte_tratado.csv", index=False)

# ==========================================
# 2. CLUSTERIZAÇÃO DE BAIRROS (K-MEANS)
# ==========================================
print("\n2) Clusterizando bairros por criticidade (K-Means)...")
bairros_df = (
    df[df["BAIRRO"] != "Não Informado"]
    .groupby(["CIDADE", "BAIRRO"])
    .agg(
        total_casos=("NUM_BO", "count"),
        taxa_fisica=("VIOLENCIA_FISICA", "mean"),
        taxa_fds=("FIM_DE_SEMANA", "mean"),
        taxa_noite=("TURNO", lambda s: s.isin(["Noite", "Madrugada"]).mean())
    )
    .reset_index()
)

# Mantém bairros com pelo menos 5 ocorrências para evitar ruído
bairros_validos = bairros_df[bairros_df["total_casos"] >= 5].copy()
X_cluster = StandardScaler().fit_transform(
    bairros_validos[["total_casos", "taxa_fisica", "taxa_fds", "taxa_noite"]]
)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
bairros_validos["cluster"] = kmeans.fit_predict(X_cluster)

# Ordena clusters pelo volume médio de casos para rotular corretamente
ordem = bairros_validos.groupby("cluster")["total_casos"].mean().sort_values().index
mapa_nivel = {ordem[0]: "Baixa Prioridade", ordem[1]: "Média Prioridade", ordem[2]: "Alta Prioridade"}
bairros_validos["NIVEL_CRITICIDADE"] = bairros_validos["cluster"].map(mapa_nivel)
bairros_validos.sort_values("total_casos", ascending=False).to_csv("bairros_criticidade.csv", index=False)

print("   Distribuição de bairros por nível:")
print(bairros_validos["NIVEL_CRITICIDADE"].value_counts().to_string())

# ==========================================
# 3. TREINAMENTO DE CLASSIFICAÇÃO (3 MODELOS)
# ==========================================
print("\n3) Treinando modelos supervisionados (Violência Física vs. Ameaça)...")
features_cat = ["CIDADE", "TURNO", "DESCR_TIPOLOCAL", "DESCR_RELACIONAMENTO", "COR_CUTIS"]
features_num = ["MES", "DIA_SEMANA", "FIM_DE_SEMANA", "ALTA_TEMPORADA", "IDADE_PESSOA"]

df_ml = df.dropna(subset=["MES", "DIA_SEMANA"]).copy()
X = df_ml[features_cat + features_num]
y = df_ml["VIOLENCIA_FISICA"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocessador = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), features_cat),
        ("num", StandardScaler(), features_num),
    ]
)

modelos = {
    "Regressão Logística": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    "LightGBM": LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=42, verbose=-1),
}

resultados = []
melhor_auc = -1
melhor_nome = ""
melhor_pipe = None
melhor_pred = None

for nome, clf in modelos.items():
    pipe = Pipeline([("prep", preprocessador), ("clf", clf)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    resultados.append({
        "Modelo": nome, "Acurácia": acc, "Precisão": prec,
        "Recall": rec, "F1-Score": f1, "ROC-AUC": auc
    })

    if auc > melhor_auc:
        melhor_auc = auc
        melhor_nome = nome
        melhor_pipe = pipe
        melhor_pred = y_pred

res_df = pd.DataFrame(resultados)
print("\n--- RESULTADOS COMPARATIVOS ---")
print(res_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
res_df.to_csv("metricas_modelos.csv", index=False)

# Salva o melhor modelo para a Etapa 2 (LLM)
joblib.dump(melhor_pipe, "melhor_modelo_ml.joblib")
print(f"\nMelhor modelo salvo: {melhor_nome} (ROC-AUC = {melhor_auc:.4f})")

# ==========================================
# 4. GRÁFICOS PRONTOS PARA O ARTIGO (SBC)
# ==========================================
print("\n4) Gerando gráficos na pasta 'graficos/'...")

# Gráfico 1: Sazonalidade mensal (2023-2025 completos)
df_anos = df[df["ANO_BO"].isin([2023, 2024, 2025])]
mensal = df_anos.groupby("MES").size()
plt.figure(figsize=(8, 4.5))
cores = ["#d62728" if m in [12, 1, 2] else "#1f77b4" for m in mensal.index]
plt.bar(mensal.index, mensal.values, color=cores)
plt.title("Sazonalidade Mensal da Violência Doméstica no Litoral Norte (2023–2025)")
plt.xlabel("Mês (Vermelho = Alta Temporada)")
plt.ylabel("Número de BOs Únicos")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.savefig("graficos/sazonalidade_mensal.png", dpi=300)
plt.close()

# Gráfico 2: Top 10 Bairros Críticos
top10 = bairros_validos.sort_values("total_casos", ascending=False).head(10)
top10["LABEL"] = top10["BAIRRO"] + " (" + top10["CIDADE"] + ")"
plt.figure(figsize=(9, 5))
sns.barplot(data=top10, x="total_casos", y="LABEL", hue="NIVEL_CRITICIDADE", dodge=False)
plt.title("Top 10 Bairros com Maior Volume de Ocorrências no Litoral Norte")
plt.xlabel("Total de BOs Únicos (2023–2026)")
plt.ylabel("")
plt.tight_layout()
plt.savefig("graficos/top_bairros_criticos.png", dpi=300)
plt.close()

# Gráfico 3: Comparação dos Modelos
res_melt = res_df.melt(id_vars="Modelo", value_vars=["Acurácia", "F1-Score", "ROC-AUC"],
                       var_name="Métrica", value_name="Valor")
plt.figure(figsize=(8, 4.5))
sns.barplot(data=res_melt, x="Modelo", y="Valor", hue="Métrica")
plt.ylim(0, 1.0)
plt.title("Comparação de Desempenho dos Modelos de Machine Learning")
plt.tight_layout()
plt.savefig("graficos/comparacao_modelos.png", dpi=300)
plt.close()

# Gráfico 4: Matriz de Confusão do Melhor Modelo
cm = confusion_matrix(y_test, melhor_pred)
plt.figure(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Ameaça", "Viol. Física"],
            yticklabels=["Ameaça", "Viol. Física"])
plt.title(f"Matriz de Confusão — {melhor_nome}")
plt.xlabel("Previsto")
plt.ylabel("Real")
plt.tight_layout()
plt.savefig("graficos/matriz_confusao.png", dpi=300)
plt.close()

print("Tudo pronto! Confira a pasta 'graficos/' e cole os resultados do terminal aqui.")